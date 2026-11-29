# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# The kernels are adapted from LightLLM context_attention_fwd and vLLM's
# chunked-prefill implementation. They are intentionally specialized for the
# LingBot MI210 Q=581 paged-prefill workload.

"""MI210-only exact-shape partitioned paged attention."""

import math

import torch
from vllm.triton_utils import tl, triton

BLOCK_M = 128
BLOCK_N = 32
CTX_TILE = 64
CTX_PARTITION = 4608
QUERY_TOKENS = 581
HEADS = 16
HEAD_DIM = 64
PAGE_SIZE = 576
NUM_Q_TILES = 5
SCALAR_LOOKUP_MIN_CONTEXT = 41477

# Triton 3.5 rejects ordinary Python globals inside JIT functions. Keep a
# distinct constexpr spelling for the frozen launch/shape constants.
T_BLOCK_M = tl.constexpr(BLOCK_M)
T_BLOCK_N = tl.constexpr(BLOCK_N)
T_CTX_TILE = tl.constexpr(CTX_TILE)
T_CTX_PARTITION = tl.constexpr(CTX_PARTITION)
T_QUERY_TOKENS = tl.constexpr(QUERY_TOKENS)
T_HEAD_DIM = tl.constexpr(HEAD_DIM)
T_PAGE_SIZE = tl.constexpr(PAGE_SIZE)


class PartitionedAttentionWorkspace:
    """Cache-owned scratch and output, fixed at construction time.

    One cache serializes layer launches on one stream. Concurrent streams need
    separate cache/workspace instances.
    """

    def __init__(self, max_context: int, device: torch.device):
        if max_context < 0:
            raise ValueError("max_context must be non-negative")
        self.max_context = max_context
        self.num_parts = max(1, math.ceil(max_context / CTX_PARTITION))
        shape = (HEADS, NUM_Q_TILES, self.num_parts, BLOCK_M)
        # Partial numerators are not normalized until the reducer. FP32 avoids
        # overflow for finite, high-magnitude values across a 4,608-token part.
        self.acc = torch.empty((*shape, HEAD_DIM), dtype=torch.float32, device=device)
        self.maximum = torch.empty(shape, dtype=torch.float32, device=device)
        self.denominator = torch.empty(shape, dtype=torch.float32, device=device)
        self.output = torch.empty(
            (QUERY_TOKENS, HEADS, HEAD_DIM), dtype=torch.bfloat16, device=device
        )
        self.device = self.output.device

    @property
    def data_ptrs(self):
        return (
            self.acc.data_ptr(),
            self.maximum.data_ptr(),
            self.denominator.data_ptr(),
            self.output.data_ptr(),
        )

    @property
    def allocated_bytes(self):
        return sum(
            item.numel() * item.element_size()
            for item in (self.acc, self.maximum, self.denominator, self.output)
        )


def _is_gfx90a(device, properties_getter=torch.cuda.get_device_properties):
    """Match the physical architecture, ignoring ROCm feature suffixes."""
    try:
        properties = properties_getter(device)
    except (AssertionError, RuntimeError, ValueError):
        return False
    architecture = getattr(
        properties, "gcnArchName", getattr(properties, "gcn_arch_name", "")
    )
    return isinstance(architecture, str) and architecture.split(":", 1)[0] == "gfx90a"


def supports_cache_configuration(
    *, heads, dim, patches, special, scale, window, capacity, device
):
    """Gate the specialization to the exact physically qualified configuration."""
    return (
        (heads, dim, patches, special, scale, window, capacity)
        == (HEADS, HEAD_DIM, PAGE_SIZE, 5, 8, 64, 1024)
        and _is_gfx90a(device)
    )


def is_eligible(q, k, v, key_cache, value_cache, block_table, workspace):
    """Return whether inputs match the sole qualified MI210 specialization."""
    if torch.version.hip is None or not _is_gfx90a(workspace.device):
        return False
    tensors = (q, k, v)
    if any(item is None for item in tensors):
        return False
    if any(item.shape != (QUERY_TOKENS, HEADS, HEAD_DIM) for item in tensors):
        return False
    if any(item.dtype != torch.bfloat16 for item in tensors):
        return False
    if any(not item.is_cuda or item.device != workspace.device for item in tensors):
        return False
    if key_cache.dtype != torch.bfloat16 or value_cache.dtype != torch.bfloat16:
        return False
    if key_cache.device != workspace.device or value_cache.device != workspace.device:
        return False
    if key_cache.ndim != 5 or value_cache.ndim != 4:
        return False
    if key_cache.shape[0] != value_cache.shape[0]:
        return False
    if key_cache.shape[1] != HEADS or value_cache.shape[1] != HEADS:
        return False
    if key_cache.shape[2:] != (8, PAGE_SIZE, 8):
        return False
    if value_cache.shape[2:] != (HEAD_DIM, PAGE_SIZE):
        return False
    expected_page_stride = HEADS * HEAD_DIM * PAGE_SIZE
    if key_cache.stride() != (expected_page_stride, 36864, 4608, 8, 1):
        return False
    if value_cache.stride() != (expected_page_stride, 36864, PAGE_SIZE, 1):
        return False
    return (
        block_table.dtype == torch.int32
        and block_table.is_cuda
        and block_table.device == workspace.device
        and block_table.ndim == 1
        and block_table.is_contiguous()
    )


def _validate_metadata(prefix_length, block_table, key_cache, value_cache, workspace):
    if not isinstance(prefix_length, int) or prefix_length < 0:
        raise ValueError("prefix length must be a non-negative integer")
    if prefix_length > workspace.max_context:
        raise ValueError("prefix length exceeds workspace maximum")
    required = math.ceil(prefix_length / PAGE_SIZE)
    if block_table.numel() < required:
        raise ValueError("block table is shorter than the logical prefix")
    if required:
        used = block_table[:required]
        # Deliberately synchronizes before either kernel can launch.
        low = int(used.min().item())
        high = int(used.max().item())
        if low < 0 or high >= key_cache.shape[0] or high >= value_cache.shape[0]:
            raise ValueError("physical page ID is outside cache allocation")


@triton.jit
def _partition_context_kernel(
    Q,
    KCache,
    VCache,
    BlockTable,
    PrefixLength,
    TmpAcc,
    TmpM,
    TmpL,
    stride_qt: tl.constexpr,
    stride_qh: tl.constexpr,
    stride_qd: tl.constexpr,
    stride_kp: tl.constexpr,
    stride_kh: tl.constexpr,
    stride_kd: tl.constexpr,
    stride_kt: tl.constexpr,
    stride_kx: tl.constexpr,
    stride_vp: tl.constexpr,
    stride_vh: tl.constexpr,
    stride_vd: tl.constexpr,
    stride_vt: tl.constexpr,
    stride_ah: tl.constexpr,
    stride_aq: tl.constexpr,
    stride_ap: tl.constexpr,
    stride_am: tl.constexpr,
    stride_mh: tl.constexpr,
    stride_mq: tl.constexpr,
    stride_mp: tl.constexpr,
    NUM_PARTS: tl.constexpr,
    PAGE_ALIGNED: tl.constexpr,
):
    head = tl.program_id(0)
    qp = tl.program_id(1)
    q_tile = qp // NUM_PARTS
    part = qp % NUM_PARTS
    part_start = part * T_CTX_PARTITION
    offs_ml = tl.arange(0, T_BLOCK_M)
    offs_m = q_tile * T_BLOCK_M + offs_ml
    offs_d = tl.arange(0, T_HEAD_DIM)
    q_valid = offs_m < T_QUERY_TOKENS
    q_ptr = (
        Q + offs_m[:, None] * stride_qt + head * stride_qh + offs_d[None, :] * stride_qd
    )
    q = tl.load(q_ptr, mask=q_valid[:, None], other=0.0)
    m_i = tl.full([T_BLOCK_M], float("-inf"), tl.float32)
    l_i = tl.zeros([T_BLOCK_M], tl.float32)
    acc = tl.zeros([T_BLOCK_M, T_HEAD_DIM], tl.float32)
    offs_n = tl.arange(0, T_CTX_TILE)
    x = T_HEAD_DIM // 8
    for tile in range(0, T_CTX_PARTITION, T_CTX_TILE):
        token = part_start + tile + offs_n
        valid = token < PrefixLength
        if PAGE_ALIGNED:
            page = tl.load(BlockTable + (part_start + tile) // T_PAGE_SIZE).to(tl.int64)
            internal = (part_start + tile) % T_PAGE_SIZE + offs_n
            k_ptr = (
                KCache
                + page * stride_kp
                + head * stride_kh
                + (offs_d[:, None] // x) * stride_kd
                + internal[None, :] * stride_kt
                + (offs_d[:, None] % x) * stride_kx
            )
            v_ptr = (
                VCache
                + page * stride_vp
                + head * stride_vh
                + offs_d[None, :] * stride_vd
                + internal[:, None] * stride_vt
            )
        else:
            page = tl.load(BlockTable + token // T_PAGE_SIZE, mask=valid, other=0).to(
                tl.int64
            )
            internal = token % T_PAGE_SIZE
            k_ptr = (
                KCache
                + page[None, :] * stride_kp
                + head * stride_kh
                + (offs_d[:, None] // x) * stride_kd
                + internal[None, :] * stride_kt
                + (offs_d[:, None] % x) * stride_kx
            )
            v_ptr = (
                VCache
                + page[:, None] * stride_vp
                + head * stride_vh
                + offs_d[None, :] * stride_vd
                + internal[:, None] * stride_vt
            )
        keys = tl.load(k_ptr, mask=valid[None, :], other=0.0)
        scores = (1.0 / 8.0) * tl.dot(q, keys)
        scores = tl.where(q_valid[:, None] & valid[None, :], scores, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(scores, axis=1))
        probs = tl.exp(scores - m_new[:, None])
        probs = tl.where(m_new[:, None] == float("-inf"), 0.0, probs)
        alpha = tl.exp(m_i - m_new)
        alpha = tl.where(m_i == float("-inf"), 0.0, alpha)
        values = tl.load(v_ptr, mask=valid[:, None], other=0.0)
        acc *= alpha[:, None]
        acc = tl.dot(probs.to(values.dtype), values, acc=acc)
        l_i = l_i * alpha + tl.sum(probs, axis=1)
        m_i = m_new
    moff = head * stride_mh + q_tile * stride_mq + part * stride_mp + offs_ml
    tl.store(TmpM + moff, m_i)
    tl.store(TmpL + moff, l_i)
    aoff = (
        head * stride_ah
        + q_tile * stride_aq
        + part * stride_ap
        + offs_ml[:, None] * stride_am
        + offs_d[None, :]
    )
    tl.store(TmpAcc + aoff, acc)


@triton.jit
def _partition_reduce_kernel(
    Q,
    K,
    V,
    Out,
    PrefixLength,
    TmpAcc,
    TmpM,
    TmpL,
    stride_qt: tl.constexpr,
    stride_qh: tl.constexpr,
    stride_qd: tl.constexpr,
    stride_kt: tl.constexpr,
    stride_kh: tl.constexpr,
    stride_kd: tl.constexpr,
    stride_vt: tl.constexpr,
    stride_vh: tl.constexpr,
    stride_vd: tl.constexpr,
    stride_ot: tl.constexpr,
    stride_oh: tl.constexpr,
    stride_od: tl.constexpr,
    stride_ah: tl.constexpr,
    stride_aq: tl.constexpr,
    stride_ap: tl.constexpr,
    stride_am: tl.constexpr,
    stride_mh: tl.constexpr,
    stride_mq: tl.constexpr,
    stride_mp: tl.constexpr,
    NUM_PARTS: tl.constexpr,
    NUM_PARTS_PADDED: tl.constexpr,
):
    head = tl.program_id(0)
    q_tile = tl.program_id(1)
    offs_ml = tl.arange(0, T_BLOCK_M)
    offs_m = q_tile * T_BLOCK_M + offs_ml
    offs_d = tl.arange(0, T_HEAD_DIM)
    q_valid = offs_m < T_QUERY_TOKENS
    actual_parts = (PrefixLength + T_CTX_PARTITION - 1) // T_CTX_PARTITION
    offs_p = tl.arange(0, NUM_PARTS_PADDED)
    p_valid = (offs_p < actual_parts) & (offs_p < NUM_PARTS)
    mbase = head * stride_mh + q_tile * stride_mq
    partial_m = tl.load(
        TmpM + mbase + offs_p[:, None] * stride_mp + offs_ml[None, :],
        mask=p_valid[:, None],
        other=float("-inf"),
    )
    partial_l = tl.load(
        TmpL + mbase + offs_p[:, None] * stride_mp + offs_ml[None, :],
        mask=p_valid[:, None],
        other=0.0,
    )
    m_i = tl.max(partial_m, axis=0)
    weights = tl.exp(partial_m - m_i[None, :])
    weights = tl.where(p_valid[:, None] & (partial_m > float("-inf")), weights, 0.0)
    l_i = tl.sum(partial_l * weights, axis=0)
    acc = tl.zeros([T_BLOCK_M, T_HEAD_DIM], tl.float32)
    abase = head * stride_ah + q_tile * stride_aq
    for part in range(NUM_PARTS):
        pm = tl.load(TmpM + mbase + part * stride_mp + offs_ml)
        partial = tl.load(
            TmpAcc
            + abase
            + part * stride_ap
            + offs_ml[:, None] * stride_am
            + offs_d[None, :]
        )
        weight = tl.exp(pm - m_i)
        weight = tl.where((part < actual_parts) & (pm > float("-inf")), weight, 0.0)
        acc += partial * weight[:, None]
    q_ptr = (
        Q + offs_m[:, None] * stride_qt + head * stride_qh + offs_d[None, :] * stride_qd
    )
    q = tl.load(q_ptr, mask=q_valid[:, None], other=0.0)
    offs_n = tl.arange(0, T_BLOCK_N)
    for start in range(0, 608, T_BLOCK_N):
        valid = start + offs_n < T_QUERY_TOKENS
        k_ptr = (
            K
            + (start + offs_n[None, :]) * stride_kt
            + head * stride_kh
            + offs_d[:, None] * stride_kd
        )
        v_ptr = (
            V
            + (start + offs_n[:, None]) * stride_vt
            + head * stride_vh
            + offs_d[None, :] * stride_vd
        )
        keys = tl.load(k_ptr, mask=valid[None, :], other=0.0)
        values = tl.load(v_ptr, mask=valid[:, None], other=0.0)
        scores = (1.0 / 8.0) * tl.dot(q, keys)
        scores = tl.where(q_valid[:, None] & valid[None, :], scores, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(scores, axis=1))
        probs = tl.exp(scores - m_new[:, None])
        probs = tl.where(m_new[:, None] == float("-inf"), 0.0, probs)
        alpha = tl.exp(m_i - m_new)
        alpha = tl.where(m_i == float("-inf"), 0.0, alpha)
        acc *= alpha[:, None]
        acc = tl.dot(probs.to(values.dtype), values, acc=acc)
        l_i = l_i * alpha + tl.sum(probs, axis=1)
        m_i = m_new
    result = acc / (l_i[:, None] + 1e-10)
    out_ptr = (
        Out
        + offs_m[:, None] * stride_ot
        + head * stride_oh
        + offs_d[None, :] * stride_od
    )
    tl.store(out_ptr, result, mask=q_valid[:, None])


@triton.jit
def _hybrid_full_context_kernel(
    Q,
    KCache,
    VCache,
    BlockTable,
    TmpAcc,
    TmpM,
    TmpL,
    stride_qt: tl.constexpr,
    stride_qh: tl.constexpr,
    stride_qd: tl.constexpr,
    stride_kp: tl.constexpr,
    stride_kh: tl.constexpr,
    stride_kd: tl.constexpr,
    stride_kt: tl.constexpr,
    stride_kx: tl.constexpr,
    stride_vp: tl.constexpr,
    stride_vh: tl.constexpr,
    stride_vd: tl.constexpr,
    stride_vt: tl.constexpr,
    stride_ah: tl.constexpr,
    stride_aq: tl.constexpr,
    stride_ap: tl.constexpr,
    stride_am: tl.constexpr,
    stride_mh: tl.constexpr,
    stride_mq: tl.constexpr,
    stride_mp: tl.constexpr,
):
    head = tl.program_id(0)
    qp = tl.program_id(1)
    q_tile = qp // 9
    part = qp % 9
    part_start = part * T_CTX_PARTITION
    offs_ml = tl.arange(0, T_BLOCK_M)
    offs_m = q_tile * T_BLOCK_M + offs_ml
    offs_d = tl.arange(0, T_HEAD_DIM)
    q_valid = offs_m < T_QUERY_TOKENS
    q = tl.load(
        Q
        + offs_m[:, None] * stride_qt
        + head * stride_qh
        + offs_d[None, :] * stride_qd,
        mask=q_valid[:, None],
        other=0.0,
    )
    m_i = tl.full([T_BLOCK_M], float("-inf"), tl.float32)
    l_i = tl.zeros([T_BLOCK_M], tl.float32)
    acc = tl.zeros([T_BLOCK_M, T_HEAD_DIM], tl.float32)
    offs_n = tl.arange(0, T_CTX_TILE)
    x = T_HEAD_DIM // 8
    for tile in range(0, T_CTX_PARTITION, T_CTX_TILE):
        token = part_start + tile + offs_n
        page = tl.load(BlockTable + token // T_PAGE_SIZE).to(tl.int64)
        internal = token % T_PAGE_SIZE
        keys = tl.load(
            KCache
            + page[None, :] * stride_kp
            + head * stride_kh
            + (offs_d[:, None] // x) * stride_kd
            + internal[None, :] * stride_kt
            + (offs_d[:, None] % x) * stride_kx
        )
        values = tl.load(
            VCache
            + page[:, None] * stride_vp
            + head * stride_vh
            + offs_d[None, :] * stride_vd
            + internal[:, None] * stride_vt
        )
        scores = (1.0 / 8.0) * tl.dot(q, keys)
        scores = tl.where(q_valid[:, None], scores, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(scores, axis=1))
        probs = tl.exp(scores - m_new[:, None])
        probs = tl.where(m_new[:, None] == float("-inf"), 0.0, probs)
        alpha = tl.where(m_i == float("-inf"), 0.0, tl.exp(m_i - m_new))
        acc *= alpha[:, None]
        acc = tl.dot(probs.to(values.dtype), values, acc=acc)
        l_i = l_i * alpha + tl.sum(probs, axis=1)
        m_i = m_new
    moff = head * stride_mh + q_tile * stride_mq + part * stride_mp + offs_ml
    tl.store(TmpM + moff, m_i)
    tl.store(TmpL + moff, l_i)
    aoff = (
        head * stride_ah
        + q_tile * stride_aq
        + part * stride_ap
        + offs_ml[:, None] * stride_am
        + offs_d[None, :]
    )
    tl.store(TmpAcc + aoff, acc)


@triton.jit
def _hybrid_tail_current_kernel(
    Q,
    K,
    V,
    KCache,
    VCache,
    BlockTable,
    PrefixLength,
    TmpAcc,
    TmpM,
    TmpL,
    stride_qt: tl.constexpr,
    stride_qh: tl.constexpr,
    stride_qd: tl.constexpr,
    stride_kt0: tl.constexpr,
    stride_kh0: tl.constexpr,
    stride_kd0: tl.constexpr,
    stride_vt0: tl.constexpr,
    stride_vh0: tl.constexpr,
    stride_vd0: tl.constexpr,
    stride_kp: tl.constexpr,
    stride_kh: tl.constexpr,
    stride_kd: tl.constexpr,
    stride_kt: tl.constexpr,
    stride_kx: tl.constexpr,
    stride_vp: tl.constexpr,
    stride_vh: tl.constexpr,
    stride_vd: tl.constexpr,
    stride_vt: tl.constexpr,
    stride_ah: tl.constexpr,
    stride_aq: tl.constexpr,
    stride_ap: tl.constexpr,
    stride_am: tl.constexpr,
    stride_mh: tl.constexpr,
    stride_mq: tl.constexpr,
    stride_mp: tl.constexpr,
    TAIL_TILES: tl.constexpr,
):
    head = tl.program_id(0)
    q_tile = tl.program_id(1)
    offs_ml = tl.arange(0, T_BLOCK_M)
    offs_m = q_tile * T_BLOCK_M + offs_ml
    offs_d = tl.arange(0, T_HEAD_DIM)
    q_valid = offs_m < T_QUERY_TOKENS
    q = tl.load(
        Q
        + offs_m[:, None] * stride_qt
        + head * stride_qh
        + offs_d[None, :] * stride_qd,
        mask=q_valid[:, None],
        other=0.0,
    )
    m_i = tl.full([T_BLOCK_M], float("-inf"), tl.float32)
    l_i = tl.zeros([T_BLOCK_M], tl.float32)
    acc = tl.zeros([T_BLOCK_M, T_HEAD_DIM], tl.float32)
    offs_n = tl.arange(0, T_CTX_TILE)
    x = T_HEAD_DIM // 8
    tail_start = 9 * T_CTX_PARTITION
    for tile in range(0, TAIL_TILES * T_CTX_TILE, T_CTX_TILE):
        token = tail_start + tile + offs_n
        valid = token < PrefixLength
        page = tl.load(BlockTable + (tail_start + tile) // T_PAGE_SIZE).to(tl.int64)
        internal = (tail_start + tile) % T_PAGE_SIZE + offs_n
        keys = tl.load(
            KCache
            + page * stride_kp
            + head * stride_kh
            + (offs_d[:, None] // x) * stride_kd
            + internal[None, :] * stride_kt
            + (offs_d[:, None] % x) * stride_kx,
            mask=valid[None, :],
            other=0.0,
        )
        values = tl.load(
            VCache
            + page * stride_vp
            + head * stride_vh
            + offs_d[None, :] * stride_vd
            + internal[:, None] * stride_vt,
            mask=valid[:, None],
            other=0.0,
        )
        scores = (1.0 / 8.0) * tl.dot(q, keys)
        scores = tl.where(q_valid[:, None] & valid[None, :], scores, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(scores, axis=1))
        probs = tl.exp(scores - m_new[:, None])
        probs = tl.where(m_new[:, None] == float("-inf"), 0.0, probs)
        alpha = tl.where(m_i == float("-inf"), 0.0, tl.exp(m_i - m_new))
        acc *= alpha[:, None]
        acc = tl.dot(probs.to(values.dtype), values, acc=acc)
        l_i = l_i * alpha + tl.sum(probs, axis=1)
        m_i = m_new
    current = tl.arange(0, T_BLOCK_N)
    for start in range(0, 608, T_BLOCK_N):
        valid = start + current < T_QUERY_TOKENS
        keys = tl.load(
            K
            + (start + current[None, :]) * stride_kt0
            + head * stride_kh0
            + offs_d[:, None] * stride_kd0,
            mask=valid[None, :],
            other=0.0,
        )
        values = tl.load(
            V
            + (start + current[:, None]) * stride_vt0
            + head * stride_vh0
            + offs_d[None, :] * stride_vd0,
            mask=valid[:, None],
            other=0.0,
        )
        scores = (1.0 / 8.0) * tl.dot(q, keys)
        scores = tl.where(q_valid[:, None] & valid[None, :], scores, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(scores, axis=1))
        probs = tl.exp(scores - m_new[:, None])
        probs = tl.where(m_new[:, None] == float("-inf"), 0.0, probs)
        alpha = tl.where(m_i == float("-inf"), 0.0, tl.exp(m_i - m_new))
        acc *= alpha[:, None]
        acc = tl.dot(probs.to(values.dtype), values, acc=acc)
        l_i = l_i * alpha + tl.sum(probs, axis=1)
        m_i = m_new
    part = 9
    moff = head * stride_mh + q_tile * stride_mq + part * stride_mp + offs_ml
    tl.store(TmpM + moff, m_i)
    tl.store(TmpL + moff, l_i)
    aoff = (
        head * stride_ah
        + q_tile * stride_aq
        + part * stride_ap
        + offs_ml[:, None] * stride_am
        + offs_d[None, :]
    )
    tl.store(TmpAcc + aoff, acc)


@triton.jit
def _hybrid_reduce_kernel(
    Out,
    TmpAcc,
    TmpM,
    TmpL,
    stride_ot: tl.constexpr,
    stride_oh: tl.constexpr,
    stride_od: tl.constexpr,
    stride_ah: tl.constexpr,
    stride_aq: tl.constexpr,
    stride_ap: tl.constexpr,
    stride_am: tl.constexpr,
    stride_mh: tl.constexpr,
    stride_mq: tl.constexpr,
    stride_mp: tl.constexpr,
    NUM_PARTS: tl.constexpr,
):
    head = tl.program_id(0)
    q_tile = tl.program_id(1)
    offs_ml = tl.arange(0, T_BLOCK_M)
    offs_m = q_tile * T_BLOCK_M + offs_ml
    offs_d = tl.arange(0, T_HEAD_DIM)
    q_valid = offs_m < T_QUERY_TOKENS
    offs_p = tl.arange(0, 16)
    p_valid = offs_p < NUM_PARTS
    mbase = head * stride_mh + q_tile * stride_mq
    partial_m = tl.load(
        TmpM + mbase + offs_p[:, None] * stride_mp + offs_ml[None, :],
        mask=p_valid[:, None],
        other=float("-inf"),
    )
    partial_l = tl.load(
        TmpL + mbase + offs_p[:, None] * stride_mp + offs_ml[None, :],
        mask=p_valid[:, None],
        other=0.0,
    )
    m_i = tl.max(partial_m, axis=0)
    weights = tl.where(
        p_valid[:, None] & (partial_m > float("-inf")),
        tl.exp(partial_m - m_i[None, :]),
        0.0,
    )
    l_i = tl.sum(partial_l * weights, axis=0)
    acc = tl.zeros([T_BLOCK_M, T_HEAD_DIM], tl.float32)
    abase = head * stride_ah + q_tile * stride_aq
    for part in range(NUM_PARTS):
        pm = tl.load(TmpM + mbase + part * stride_mp + offs_ml)
        partial = tl.load(
            TmpAcc
            + abase
            + part * stride_ap
            + offs_ml[:, None] * stride_am
            + offs_d[None, :]
        )
        weight = tl.where(pm > float("-inf"), tl.exp(pm - m_i), 0.0)
        acc += partial * weight[:, None]
    tl.store(
        Out
        + offs_m[:, None] * stride_ot
        + head * stride_oh
        + offs_d[None, :] * stride_od,
        acc / (l_i[:, None] + 1e-10),
        mask=q_valid[:, None],
    )


@torch.inference_mode()
def partitioned_attention(
    q,
    k,
    v,
    key_cache,
    value_cache,
    block_table,
    prefix_length,
    workspace,
    *,
    validate_metadata=True,
):
    """Launch after preflight; returned output is borrowed until the next call.

    A cache owns one workspace and serializes layer calls on one CUDA stream.
    Callers that retain an output across another invocation must clone it.
    """
    if not is_eligible(q, k, v, key_cache, value_cache, block_table, workspace):
        raise ValueError("inputs are not eligible for partitioned attention")
    if validate_metadata:
        _validate_metadata(
            prefix_length, block_table, key_cache, value_cache, workspace
        )
    if prefix_length >= SCALAR_LOOKUP_MIN_CONTEXT:
        common = {"num_warps": 4, "num_stages": 2, "kpack": 2, "waves_per_eu": 2}
        _hybrid_full_context_kernel[(HEADS, NUM_Q_TILES * 9)](
            q,
            key_cache,
            value_cache,
            block_table,
            workspace.acc,
            workspace.maximum,
            workspace.denominator,
            *q.stride(),
            *key_cache.stride(),
            *value_cache.stride(),
            *workspace.acc.stride()[:4],
            *workspace.maximum.stride()[:3],
            **common,
        )
        tail_tiles = math.ceil((prefix_length - 9 * CTX_PARTITION) / CTX_TILE)
        _hybrid_tail_current_kernel[(HEADS, NUM_Q_TILES)](
            q,
            k,
            v,
            key_cache,
            value_cache,
            block_table,
            prefix_length,
            workspace.acc,
            workspace.maximum,
            workspace.denominator,
            *q.stride(),
            *k.stride(),
            *v.stride(),
            *key_cache.stride(),
            *value_cache.stride(),
            *workspace.acc.stride()[:4],
            *workspace.maximum.stride()[:3],
            TAIL_TILES=tail_tiles,
            **common,
        )
        _hybrid_reduce_kernel[(HEADS, NUM_Q_TILES)](
            workspace.output,
            workspace.acc,
            workspace.maximum,
            workspace.denominator,
            *workspace.output.stride(),
            *workspace.acc.stride()[:4],
            *workspace.maximum.stride()[:3],
            NUM_PARTS=10,
            num_warps=4,
            num_stages=1,
            kpack=2,
            waves_per_eu=2,
        )
        return workspace.output
    parts = max(1, math.ceil(prefix_length / CTX_PARTITION))
    page_aligned = prefix_length >= SCALAR_LOOKUP_MIN_CONTEXT
    _partition_context_kernel[(HEADS, NUM_Q_TILES * parts)](
        q,
        key_cache,
        value_cache,
        block_table,
        prefix_length,
        workspace.acc,
        workspace.maximum,
        workspace.denominator,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        key_cache.stride(0),
        key_cache.stride(1),
        key_cache.stride(2),
        key_cache.stride(3),
        key_cache.stride(4),
        value_cache.stride(0),
        value_cache.stride(1),
        value_cache.stride(2),
        value_cache.stride(3),
        workspace.acc.stride(0),
        workspace.acc.stride(1),
        workspace.acc.stride(2),
        workspace.acc.stride(3),
        workspace.maximum.stride(0),
        workspace.maximum.stride(1),
        workspace.maximum.stride(2),
        NUM_PARTS=parts,
        PAGE_ALIGNED=page_aligned,
        num_warps=4,
        num_stages=1,
        kpack=2,
        waves_per_eu=2,
    )
    _partition_reduce_kernel[(HEADS, NUM_Q_TILES)](
        q,
        k,
        v,
        workspace.output,
        prefix_length,
        workspace.acc,
        workspace.maximum,
        workspace.denominator,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        workspace.output.stride(0),
        workspace.output.stride(1),
        workspace.output.stride(2),
        workspace.acc.stride(0),
        workspace.acc.stride(1),
        workspace.acc.stride(2),
        workspace.acc.stride(3),
        workspace.maximum.stride(0),
        workspace.maximum.stride(1),
        workspace.maximum.stride(2),
        NUM_PARTS=parts,
        NUM_PARTS_PADDED=triton.next_power_of_2(parts),
        num_warps=4,
        num_stages=1,
        kpack=2,
        waves_per_eu=2,
    )
    return workspace.output
