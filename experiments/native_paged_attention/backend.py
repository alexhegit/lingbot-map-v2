"""Graph-callable prototype. The cache writer and split-K reducer stay in Triton."""

import ctypes
import os

import torch
import triton

from lingbot_map2.layers.rocm_paged_attention import (
    PagedAttention,
    _merge,
    _store_packed,
)


class NativePagedAttention(PagedAttention):
    def __init__(
        self, capacity, device, *, block_m=128, part_pages=4, tile=64, schedule=2
    ):
        super().__init__(capacity, device, block_m=block_m, part_pages=part_pages)
        self._library = ctypes.CDLL(os.environ["MAP2_NATIVE_HIP_LIBRARY"])
        self._launch = self._library.paged_partition
        self._launch.argtypes = (
            [ctypes.c_void_p] * 7 + [ctypes.c_int] * 7 + [ctypes.c_void_p]
        )
        self._launch.restype = ctypes.c_int
        self.tile = tile
        self.schedule = schedule

    def run_graph(
        self, query, key, value, pool, page_ids, meta, *, specials_first=False
    ):
        if (
            query.shape != (581, 16, 64)
            or not query.is_cuda
            or query.dtype != torch.bfloat16
            or pool.dtype != torch.bfloat16
            or query.data_ptr() % 8
            or pool.data_ptr() % 16
            or query.stride(0) % 4
            or query.stride(1) % 4
            or query.stride(-1) != 1
            or pool.stride() != (1179648, 589824, 64, 36864, 1)
        ):
            return super().run_graph(
                query, key, value, pool, page_ids, meta, specials_first=specials_first
            )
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
        output = torch.empty(query.shape, device=query.device, dtype=query.dtype)
        stream = torch.cuda.current_stream(query.device).cuda_stream
        code = self._launch(
            query.data_ptr(),
            pool.data_ptr(),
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
            self.schedule,
            stream,
        )
        if code:
            raise RuntimeError(
                f"native HIP paged partition launch failed: HIP status {code}"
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
