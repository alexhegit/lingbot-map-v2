"""Split-K noncausal paged attention for the MI300X streaming geometry."""

import torch
import triton
import triton.language as tl


@triton.jit
def _partition(
    Q,
    KV,
    Pages,
    Partial,
    Maxima,
    Sums,
    n_pages,
    last_len,
    BM: tl.constexpr,
    BN: tl.constexpr,
    PART: tl.constexpr,
    GRAPH: tl.constexpr,
    KV_TOKEN: tl.constexpr,
    KV_HEAD: tl.constexpr,
    Q_TOKEN: tl.constexpr,
    Q_HEAD: tl.constexpr,
    STAGES: tl.constexpr,
    SCRATCH_PARTS: tl.constexpr,
):
    # Nearby launches cover adjacent heads in the same query tile and partition.
    head, qb, part = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    if GRAPH:
        last_len = tl.load(n_pages + 1)
        n_pages = tl.load(n_pages)
    if part * PART < n_pages:
        m = tl.arange(0, BM)
        d = tl.arange(0, 64)
        n = tl.arange(0, BN)
        q_row = qb * BM + m
        q = tl.load(
            Q + q_row[:, None] * Q_TOKEN + head * Q_HEAD + d[None, :],
            q_row[:, None] < 581,
            0,
        )
        maximum = tl.full((BM,), float("-inf"), tl.float32)
        total = tl.full((BM,), 0, tl.float32)
        acc = tl.full((BM, 64), 0, tl.float32)
        first = part * PART
        for p in range(tl.minimum(PART, n_pages - first)):
            page = first + p
            physical = tl.load(Pages + page)
            limit = tl.where(page == n_pages - 1, last_len, 576)
            base = KV + physical.to(tl.int64) * (2 * 576 * 16 * 64)
            # A single stage is faster for these 64-token K/V tiles on gfx942.
            start_address = base + n[:, None] * KV_TOKEN + head * KV_HEAD + d[None, :]
            k = tl.load(start_address, n[:, None] < limit, 0)
            for tile in tl.range(0, tl.cdiv(limit, BN), num_stages=STAGES):
                row = tile * BN + n
                address = base + row[:, None] * KV_TOKEN + head * KV_HEAD + d[None, :]
                logits = tl.dot(q, tl.trans(k)) * 0.18033688011112042
                logits = tl.where(row[None, :] < limit, logits, float("-inf"))
                updated = tl.maximum(maximum, tl.max(logits, 1))
                alpha = tl.exp2(maximum - updated)
                prob = tl.exp2(logits - updated[:, None])
                scaled = acc * alpha[:, None]
                v = tl.load(address + 576 * 16 * 64, row[:, None] < limit, 0)
                bits = prob.to(tl.uint32, bitcast=True)
                rounded = (bits + 32767 + ((bits >> 16) & 1)) >> 16
                pbf = rounded.to(tl.uint16).to(tl.bfloat16, bitcast=True)
                acc = tl.dot(pbf, v, scaled)
                next_row = row + BN
                next_address = base + next_row[:, None] * KV_TOKEN + head * KV_HEAD + d[None, :]
                k = tl.load(next_address, next_row[:, None] < limit, 0)
                total = total * alpha + tl.sum(prob, 1)
                maximum = updated
        row = ((qb * 16 + head) * SCRATCH_PARTS + part) * BM + m
        tl.store(Partial + row[:, None] * 64 + d[None, :], acc)
        tl.store(Maxima + row, maximum)
        tl.store(Sums + row, total)


@triton.jit
def _merge(
    Partial,
    Maxima,
    Sums,
    Output,
    parts,
    BM: tl.constexpr,
    BP: tl.constexpr,
    MR: tl.constexpr,
    PART: tl.constexpr,
    GRAPH: tl.constexpr,
    SCRATCH_PARTS: tl.constexpr,
):
    if GRAPH:
        parts = tl.cdiv(tl.load(parts), PART)
    group, head = tl.program_id(0), tl.program_id(1)
    q = group * MR + tl.arange(0, MR)
    p = tl.arange(0, BP)
    d = tl.arange(0, 64)
    row = (((q[None, :] // BM) * 16 + head) * SCRATCH_PARTS + p[:, None]) * BM
    row += q[None, :] % BM
    valid = (p[:, None] < parts) & (q[None, :] < 581)
    maximum = tl.load(Maxima + row, valid, float("-inf"))
    denominator = tl.load(Sums + row, valid, 0)
    largest = tl.max(maximum, 0)
    weight = tl.exp2(maximum - tl.where(q < 581, largest, 0)[None, :])
    acc = tl.load(
        Partial + row[:, :, None] * 64 + d[None, None, :], valid[:, :, None], 0
    )
    value = tl.sum(acc * weight[:, :, None], 0)
    total = tl.sum(denominator * weight, 0)
    tl.store(
        Output + (q[:, None] * 16 + head) * 64 + d[None, :],
        value / total[:, None],
        q[:, None] < 581,
    )


@triton.jit
def _store_packed(
    K,
    V,
    KV,
    Meta,
    KS: tl.constexpr,
    VS: tl.constexpr,
    BLOCK: tl.constexpr,
    KV_TOKEN: tl.constexpr,
    KV_HEAD: tl.constexpr,
    SPECIALS_FIRST: tl.constexpr,
):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    token, head, channel = idx // 1024, idx // 64 % 16, idx % 64
    is_patch = token < 576
    special = tl.load(Meta + 3) + token - 576
    page = tl.where(is_patch, tl.load(Meta + 2), special // 576)
    row = tl.where(is_patch, token, special % 576)
    dst = page.to(tl.int64) * (1152 * 1024) + row * KV_TOKEN + head * KV_HEAD + channel
    source = tl.where(is_patch, token + 5, token - 576) if SPECIALS_FIRST else token
    k_idx = head * KS[0] + source * KS[1] + channel * KS[2]
    v_idx = head * VS[0] + source * VS[1] + channel * VS[2]
    k = tl.load(K + k_idx, token < 581, 0)
    v = tl.load(V + v_idx, token < 581, 0)
    tl.store(KV + dst, k, token < 581)
    tl.store(KV + dst + 576 * 1024, v, token < 581)


class PagedAttention:
    """Reuse scratch space across layers on the same stream."""

    def __init__(self, capacity, device, *, block_m=128, part_pages=4, block_n=64, stages=1, warps=4, waves=3, kpack=1, matrix=0, merge_rows=16, merge_warps=4, hint="none"):
        self.block_m = block_m
        self.part_pages = part_pages
        self.block_n = block_n
        self.stages = stages
        self.warps = warps
        self.waves = waves
        self.kpack = kpack
        self.matrix = matrix
        self.merge_rows = merge_rows
        self.merge_warps = merge_warps
        self.hint = hint
        q_blocks = triton.cdiv(581, block_m)
        self.max_parts = triton.cdiv(capacity, part_pages)
        rows = self.max_parts * q_blocks * 16 * block_m
        self.partial = torch.empty((rows, 64), device=device, dtype=torch.float32)
        self.maxima = torch.empty(rows, device=device, dtype=torch.float32)
        self.sums = torch.empty_like(self.maxima)

    @staticmethod
    def pool(shape, *, device, dtype):
        # Retain [page, K/V, token, head, dim] indexing for both cache writers.
        # Within a page the tokens for one head are contiguous.
        return torch.empty_strided(
            shape,
            (2 * 576 * 1024, 576 * 1024, 64, 576 * 64, 1),
            device=device,
            dtype=dtype,
        )

    def run(self, query, pool, page_ids, page_count, last_len):
        parts = triton.cdiv(page_count, self.part_pages)
        output = torch.empty(query.shape, device=query.device, dtype=query.dtype)
        q_blocks = triton.cdiv(581, self.block_m)
        _partition[(16, q_blocks, parts)](
            query,
            pool,
            page_ids,
            self.partial,
            self.maxima,
            self.sums,
            page_count,
            last_len,
            self.block_m,
            self.block_n,
            self.part_pages,
            False,
            pool.stride(2),
            pool.stride(3),
            query.stride(0),
            query.stride(1),
            self.stages,
            self.max_parts,
            num_warps=self.warps,
            waves_per_eu=self.waves,
            kpack=self.kpack,
            matrix_instr_nonkdim=self.matrix,
            schedule_hint=self.hint,
        )
        _merge[(triton.cdiv(581, self.merge_rows), 16)](
            self.partial,
            self.maxima,
            self.sums,
            output,
            parts,
            self.block_m,
            triton.next_power_of_2(parts),
            self.merge_rows,
            self.part_pages,
            False,
            self.max_parts,
            num_warps=self.merge_warps,
        )
        return output

    def run_graph(
        self, query, key, value, pool, page_ids, meta, *, specials_first=False
    ):
        """Append to scratch slots and attend using graph-owned GPU metadata."""
        _store_packed[(triton.cdiv(581 * 1024, 2048),)](
            key,
            value,
            pool,
            meta,
            key.stride(),
            value.stride(),
            2048,
            pool.stride(2),
            pool.stride(3),
            specials_first,
            num_warps=4,
        )
        q_blocks = triton.cdiv(581, self.block_m)
        output = torch.empty(query.shape, device=query.device, dtype=query.dtype)
        _partition[(16, q_blocks, self.max_parts)](
            query,
            pool,
            page_ids,
            self.partial,
            self.maxima,
            self.sums,
            meta,
            0,
            self.block_m,
            self.block_n,
            self.part_pages,
            True,
            pool.stride(2),
            pool.stride(3),
            query.stride(0),
            query.stride(1),
            self.stages,
            self.max_parts,
            num_warps=self.warps,
            waves_per_eu=self.waves,
            kpack=self.kpack,
            matrix_instr_nonkdim=self.matrix,
            schedule_hint=self.hint,
        )
        _merge[(triton.cdiv(581, self.merge_rows), 16)](
            self.partial,
            self.maxima,
            self.sums,
            output,
            meta,
            self.block_m,
            triton.next_power_of_2(self.max_parts),
            self.merge_rows,
            self.part_pages,
            True,
            self.max_parts,
            num_warps=self.merge_warps,
        )
        return output
