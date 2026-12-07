"""Fixed-context FP32 camera attention and INT8-weight projection on gfx942."""

import torch
import triton
import triton.language as tl


@triton.jit
def _camera_partition(
    Q,
    K,
    V,
    NewK,
    NewV,
    Index,
    Partial,
    Maxima,
    Sums,
    CAP: tl.constexpr,
    PARTS: tl.constexpr,
    K_TILE: tl.constexpr,
    Q_HEAD: tl.constexpr,
    K_HEAD: tl.constexpr,
    V_HEAD: tl.constexpr,
    D: tl.constexpr,
):
    head, part = tl.program_id(0), tl.program_id(1)
    current = tl.load(Index).to(tl.int32)
    if part * K_TILE <= current:
        x = tl.arange(0, D)
        row = part * K_TILE + tl.arange(0, K_TILE)
        active = (row <= current) & (row < CAP)
        q = tl.load(Q + head * Q_HEAD + x)
        offset = (head * CAP + row[:, None]) * D + x[None, :]
        historical = (row < current) & (row < CAP)
        keys = tl.load(K + offset, historical[:, None], 0)
        if current // K_TILE == part:
            fresh = tl.load(NewK + head * K_HEAD + x)
            keys = tl.where(row[:, None] == current, fresh[None, :], keys)
            tl.store(K + (head * CAP + current) * D + x, fresh)
        logits = tl.sum(keys * q[None, :], 1) * (D**-0.5)
        logits = tl.where(active, logits, float("-inf"))
        maximum = tl.max(logits, 0)
        p = tl.exp(logits - maximum)
        value = tl.load(V + offset, historical[:, None], 0)
        if current // K_TILE == part:
            fresh = tl.load(NewV + head * V_HEAD + x)
            value = tl.where(row[:, None] == current, fresh[None, :], value)
            tl.store(V + (head * CAP + current) * D + x, fresh)
        numerator = tl.sum(p[:, None] * value, 0)
        pid = head * PARTS + part
        tl.store(Partial + pid * D + x, numerator)
        tl.store(Maxima + pid, maximum)
        tl.store(Sums + pid, tl.sum(p, 0))


@triton.jit
def _camera_merge(
    Partial,
    Maxima,
    Sums,
    Index,
    Out,
    PARTS: tl.constexpr,
    BP: tl.constexpr,
    K_TILE: tl.constexpr,
    D: tl.constexpr,
):
    head = tl.program_id(0)
    current = tl.load(Index).to(tl.int32)
    p = tl.arange(0, BP)
    x = tl.arange(0, D)
    row = head * PARTS + p
    active = (p * K_TILE <= current) & (p < PARTS)
    m = tl.load(Maxima + row, active, float("-inf"))
    weight = tl.exp(m - tl.max(m, 0))
    denominator = tl.sum(tl.load(Sums + row, active, 0) * weight, 0)
    a = tl.load(Partial + row[:, None] * D + x[None, :], active[:, None], 0)
    tl.store(Out + head * D + x, tl.sum(a * weight[:, None], 0) / denominator)


def attention(query, key, value, new_key, new_value, index, tile):
    _, heads, capacity, dim = key.shape
    parts = triton.cdiv(capacity, tile)
    partial = torch.empty((heads, parts, dim), dtype=torch.float32, device=query.device)
    maxima = torch.empty((heads, parts), dtype=torch.float32, device=query.device)
    sums = torch.empty_like(maxima)
    out = torch.empty(query.shape, dtype=query.dtype, device=query.device)
    _camera_partition[(heads, parts)](
        query,
        key,
        value,
        new_key,
        new_value,
        index,
        partial,
        maxima,
        sums,
        capacity,
        parts,
        tile,
        query.stride(1),
        new_key.stride(1),
        new_value.stride(1),
        dim,
        num_warps=4,
    )
    _camera_merge[(heads,)](
        partial,
        maxima,
        sums,
        index,
        out,
        parts,
        triton.next_power_of_2(parts),
        tile,
        dim,
        num_warps=4,
    )
    return out


@triton.jit
def _matrix_vector(
    X,
    W,
    S,
    Bias,
    Y,
    N: tl.constexpr,
    K: tl.constexpr,
    R: tl.constexpr,
    BK: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    n = tl.program_id(0) * R + tl.arange(0, R)
    k = tl.arange(0, BK)
    x = tl.load(X + k, k < K, 0)
    weights = tl.load(
        W + n[:, None] * K + k[None, :], (n[:, None] < N) & (k[None, :] < K), 0
    )
    scale = tl.load(S + n, n < N, 0)
    y = tl.sum(weights.to(tl.float32) * x[None, :], 1) * scale
    if HAS_BIAS:
        y += tl.load(Bias + n, n < N, 0)
    tl.store(Y + n, y, n < N)


def gemv(x, weight, scale, bias, rows, warps):
    n, k = weight.shape
    out = torch.empty(n, device=x.device, dtype=x.dtype)
    _matrix_vector[(triton.cdiv(n, rows),)](
        x.reshape(-1).contiguous(),
        weight,
        scale,
        bias,
        out,
        n,
        k,
        rows,
        triton.next_power_of_2(k),
        bias is not None,
        num_warps=warps,
    )
    return out


# (Output channels, input channels) selects the measured vector-reduction launch.
_GEMV_LAUNCH = {
    (6144, 2048): (8, 4),
    (2048, 2048): (8, 8),
    (8192, 2048): (4, 4),
    (2048, 8192): (4, 4),
}


class CameraProjection:
    """An INT8 copy of one FP32 linear layer for a single online camera token."""

    def __init__(self, layer):
        original = layer.weight.detach().float()
        scale = original.abs().amax(dim=1).clamp_min(1e-12) / 127
        self.weight = (
            (original / scale[:, None])
            .round()
            .clamp(-127, 127)
            .to(torch.int8)
            .contiguous()
        )
        self.scale = scale.contiguous()
        self.bias = layer.bias
        self.rows, self.warps = _GEMV_LAUNCH[original.shape]

    def __call__(self, x):
        result = gemv(x, self.weight, self.scale, self.bias, self.rows, self.warps)
        return result.reshape(*x.shape[:-1], self.weight.shape[0])
