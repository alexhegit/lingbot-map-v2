"""Experiment with a per-layer V cache in the native MFMA input layout."""

import ctypes

import torch
import triton
import triton.language as tl

from lingbot_map2.layers.rocm_paged_attention import _merge

from .backend import NativePagedAttention


@triton.jit
def _store_both(
    K,
    V,
    KV,
    PACKED,
    PACKED_K,
    META,
    KS: tl.constexpr,
    VS: tl.constexpr,
    TILE: tl.constexpr,
    SPECIALS_FIRST: tl.constexpr,
    PACK_KEYS: tl.constexpr,
):
    linear = tl.program_id(0) * TILE + tl.arange(0, TILE)
    token = linear // 1024
    head = linear // 64 % 16
    channel = linear % 64
    is_patch = token < 576
    special = tl.load(META + 3) + token - 576
    page = tl.where(is_patch, tl.load(META + 2), special // 576)
    row = tl.where(is_patch, token, special % 576)
    source = tl.where(is_patch, token + 5, token - 576) if SPECIALS_FIRST else token
    key = tl.load(K + head * KS[0] + source * KS[1] + channel * KS[2], token < 581, 0)
    value = tl.load(V + head * VS[0] + source * VS[1] + channel * VS[2], token < 581, 0)
    entry = page.to(tl.int64) * 589824 + head * 36864
    tl.store(
        KV + entry + page.to(tl.int64) * 589824 + row * 64 + channel, key, token < 581
    )
    tl.store(
        KV + entry + (page.to(tl.int64) + 1) * 589824 + row * 64 + channel,
        value,
        token < 581,
    )
    tl.store(
        PACKED + entry + (row // 4 * 64 + channel) * 4 + row % 4, value, token < 581
    )
    if PACK_KEYS:
        tl.store(
            PACKED_K + entry + (channel // 4 * 576 + row) * 4 + channel % 4,
            key,
            token < 581,
        )


class PackedVAttention(NativePagedAttention):
    def __init__(
        self, capacity, device, *, block_m=128, part_pages=4, tile=64, schedule=6
    ):
        if schedule not in (6, 7, 8, 9) or block_m not in (
            (64, 128, 256) if schedule == 8 else (64, 128)
        ):
            raise ValueError("unsupported query block for the packed-cache schedule")
        super().__init__(
            capacity, device, block_m=block_m, part_pages=part_pages, tile=tile
        )
        self._packed_launch = (
            self._library.paged_partition_cooperative_v
            if schedule == 8
            else self._library.paged_partition_cooperative_v16
            if schedule == 9
            else self._library.paged_partition_packed_v
        )
        self._packed_launch.argtypes = (
            [ctypes.c_void_p] * 8 + [ctypes.c_int] * 6 + [ctypes.c_void_p] * 2
        )
        self._packed_launch.restype = ctypes.c_int
        self._cache = {}
        self.pack_keys = schedule == 7

    def run_graph(
        self, query, key, value, pool, page_ids, meta, *, specials_first=False
    ):
        if (
            not query.is_cuda
            or query.shape != (581, 16, 64)
            or query.dtype != torch.bfloat16
            or pool.dtype != torch.bfloat16
            or query.stride(-1) != 1
            or query.data_ptr() % 8
            or pool.data_ptr() % 16
            or query.stride(0) % 4
            or query.stride(1) % 4
            or pool.stride() != (1179648, 589824, 64, 36864, 1)
        ):
            return super().run_graph(
                query, key, value, pool, page_ids, meta, specials_first=specials_first
            )
        slot = pool.data_ptr()
        cache = self._cache.get(slot)
        if cache is None:
            # Populate already-committed V before the graph is captured. The store
            # below keeps future transactional writes in both physical layouts.
            packed = (
                pool[:, 1]
                .transpose(1, 2)
                .reshape(pool.size(0), 16, 144, 4, 64)
                .transpose(3, 4)
                .contiguous()
            )
            packed_keys = None
            if self.pack_keys:
                packed_keys = (
                    pool[:, 0]
                    .transpose(1, 2)
                    .reshape(pool.size(0), 16, 576, 16, 4)
                    .transpose(2, 3)
                    .contiguous()
                )
            cache = self._cache[slot] = packed, packed_keys
        packed, packed_keys = cache
        _store_both[(triton.cdiv(581 * 1024, 2048),)](
            key,
            value,
            pool,
            packed,
            packed if packed_keys is None else packed_keys,
            meta,
            key.stride(),
            value.stride(),
            2048,
            specials_first,
            self.pack_keys,
            num_warps=4,
        )
        output = torch.empty(query.shape, device=query.device, dtype=query.dtype)
        code = self._packed_launch(
            query.data_ptr(),
            pool.data_ptr(),
            packed.data_ptr(),
            page_ids.data_ptr(),
            meta.data_ptr(),
            self.partial.data_ptr(),
            self.maxima.data_ptr(),
            self.sums.data_ptr(),
            self.max_parts,
            self.part_pages,
            query.stride(0),
            query.stride(1),
            self.block_m,
            self.tile,
            torch.cuda.current_stream(query.device).cuda_stream,
            packed_keys.data_ptr() if packed_keys is not None else None,
        )
        if code:
            raise RuntimeError(
                f"native packed-V partition launch failed: HIP status {code}"
            )
        _merge[(triton.cdiv(581, 16), 16)](
            self.partial,
            self.maxima,
            self.sums,
            output,
            meta,
            self.block_m,
            triton.next_power_of_2(self.max_parts),
            16,
            self.part_pages,
            True,
            num_warps=4,
        )
        return output
