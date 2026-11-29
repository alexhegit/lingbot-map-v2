# Copyright 2026 The Robbyant Team Authors. All rights reserved.

"""Paged patch/special KV storage for the native Map2 streaming runtime."""

import collections
import math

import torch

_AITER_REVISION = "8a198c597373ea2beef2b17b283ba44568f0d456"


class PagedKVCache:
    """An all-layer append transaction with prefix, window and special-token pages.

    One physical page per frame's patch tokens; all chronological special tokens
    occupy a packed tail. Only page IDs change on eviction or rollback. One free
    patch page and uncommitted special slots protect live state from failed heads.
    Metadata and the selected paged-attention backend are shared across all layers.
    """

    def __init__(
        self,
        *,
        layers,
        heads,
        dim,
        patches,
        special=5,
        scale=8,
        window=64,
        capacity=1024,
        device="cuda",
        dtype=torch.bfloat16,
        offload_kv=False,
        attention_backend="auto",
    ):
        if min(layers, heads, dim, patches, special, scale, window) <= 0:
            raise ValueError(
                "paged cache dimensions, prefix and window must be positive"
            )
        if capacity < scale:
            raise ValueError("capacity must accommodate the initialization prefix")
        self.layers, self.heads, self.dim = layers, heads, dim
        self.patches, self.special, self.scale, self.window = (
            patches,
            special,
            scale,
            window,
        )
        self.capacity = capacity
        self.device = torch.device(device)
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.dtype = dtype
        self.offload_kv = bool(offload_kv)
        # One extra patch page makes failed/transient steps independent of eviction.
        self.patch_pages = min(scale + window, capacity) + 1
        self.special_pages = math.ceil((capacity + 1) * special / patches)
        self.active = collections.deque()
        self.free = list(range(self.patch_pages - 1, -1, -1))
        self.count = 0
        self.pending = None
        if attention_backend == "auto":
            attention_backend = (
                "aiter" if torch.version.hip is not None else "flashinfer"
            )
        if attention_backend not in {"aiter", "flashinfer", "vllm"}:
            raise ValueError(
                "attention_backend must be auto, aiter, flashinfer or vllm"
            )
        self.attention_backend = attention_backend
        if self.offload_kv and attention_backend == "vllm":
            raise ValueError("KV offload is not supported by the vllm backend")
        self.workspace = self.wrapper = self.attention_kernel = None
        self.vllm_attention = self.vllm_paged_attention = None
        self.partition_workspace = self.partitioned_attention = None
        self.partition_is_eligible = None
        self.last_attention_path = None
        self.key_cache = self.value_cache = None
        total_pages = self.patch_pages + self.special_pages
        self.total_pages = total_pages
        if attention_backend == "vllm":
            if torch.version.hip is None:
                raise RuntimeError("the vllm backend requires ROCm PyTorch")
            try:
                from vllm.v1.attention.ops.chunked_prefill_paged_decode import (
                    chunked_prefill_paged_decode,
                )
                from vllm.v1.attention.ops.paged_attn import PagedAttention
            except ImportError as error:
                raise RuntimeError(
                    "the vllm backend requires the ROCm vLLM package"
                ) from error
            self.vllm_attention = chunked_prefill_paged_decode
            self.vllm_paged_attention = PagedAttention
            from .rocm_partitioned_attention import (
                CTX_PARTITION,
                SCALAR_LOOKUP_MIN_CONTEXT,
                PartitionedAttentionWorkspace,
                is_eligible,
                partitioned_attention,
                supports_cache_configuration,
            )

            if supports_cache_configuration(
                heads=heads,
                dim=dim,
                patches=patches,
                special=special,
                scale=scale,
                window=window,
                capacity=capacity,
                device=self.device,
            ):
                self.partition_context = CTX_PARTITION
                self.partition_scalar_min_context = SCALAR_LOOKUP_MIN_CONTEXT

                # The qualified configuration has a fixed 46,011-token bound.
                max_context = (
                    (scale + window - 1) * patches + (capacity - 1) * special
                )
                self.partition_workspace = PartitionedAttentionWorkspace(
                    max_context, self.device
                )
                self.partitioned_attention = partitioned_attention
                self.partition_is_eligible = is_eligible
            self.pool = [
                torch.empty(
                    (2, total_pages, patches * heads * dim),
                    device=device,
                    dtype=dtype,
                )
                for _ in range(layers)
            ]
            split = [
                PagedAttention.split_kv_cache(raw, heads, dim) for raw in self.pool
            ]
            self.key_cache = [item[0] for item in split]
            self.value_cache = [item[1] for item in split]
            self.vllm_scale = torch.tensor(1.0, dtype=torch.float32, device=device)
        else:
            layer_shape = (total_pages, 2, patches, heads, dim)
            if self.offload_kv:
                try:
                    self.cpu_pool = [
                        torch.empty(
                            layer_shape, device="cpu", dtype=dtype, pin_memory=True
                        )
                        for _ in range(layers)
                    ]
                except RuntimeError:
                    self.cpu_pool = [
                        torch.empty(layer_shape, device="cpu", dtype=dtype)
                        for _ in range(layers)
                    ]
                self.gpu_buf = torch.empty(layer_shape, device=device, dtype=dtype)
                self.pool = None
            else:
                self.cpu_pool = None
                self.gpu_buf = None
                self.pool = [
                    torch.empty(layer_shape, device=device, dtype=dtype)
                    for _ in range(layers)
                ]
            if attention_backend == "aiter":
                if torch.version.hip is None:
                    raise RuntimeError("the aiter backend requires ROCm PyTorch")
                try:
                    from kernels import get_kernel
                except ImportError as error:
                    raise RuntimeError(
                        "the aiter backend requires the Hugging Face kernels package"
                    ) from error
                self.attention_kernel = get_kernel(
                    "amd/aiter-flash-attn", revision=_AITER_REVISION
                )
            else:
                import flashinfer

                self.workspace = torch.empty(64 << 20, dtype=torch.uint8, device=device)
                self.wrapper = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
                    self.workspace, kv_layout="NHD", backend="fa2"
                )

    def warmup_partitioned_attention(self):
        """Compile both qualified long-context specializations before streaming."""
        if (
            self.partition_workspace is None
            or self.partition_workspace.max_context < self.partition_scalar_min_context
        ):
            return False
        q = torch.empty(
            (self.patches + self.special, self.heads, self.dim),
            dtype=self.dtype,
            device=self.device,
        )
        k = torch.empty_like(q)
        v = torch.empty_like(q)
        table = torch.zeros(
            math.ceil(self.partition_workspace.max_context / self.patches),
            dtype=torch.int32,
            device=self.device,
        )
        if not self.partition_is_eligible(
            q,
            k,
            v,
            self.key_cache[0],
            self.value_cache[0],
            table,
            self.partition_workspace,
        ):
            return False
        full_prefix = 9 * self.partition_context
        max_tail_tiles = math.ceil(
            (self.partition_workspace.max_context - full_prefix) / 64
        )
        contexts = [full_prefix, self.partition_scalar_min_context - 1]
        contexts.extend(
            max(self.partition_scalar_min_context, full_prefix + (tile - 1) * 64 + 1)
            for tile in range(1, max_tail_tiles + 1)
        )
        for context in contexts:
            self.partitioned_attention(
                q,
                k,
                v,
                self.key_cache[0],
                self.value_cache[0],
                table,
                context,
                self.partition_workspace,
            )
        return True

    def begin(self):
        if self.pending is not None:
            raise RuntimeError("nested append")
        if self.count >= self.capacity:
            raise ValueError("keyframe capacity reached")
        page = self.free[-1]
        active = list(self.active) + [(self.count, page)]
        active = [
            (i, p)
            for i, p in active
            if i < self.scale or i >= max(self.scale, self.count + 1 - self.window)
        ]
        tokens = (self.count + 1) * self.special
        pages = [p for _, p in active] + list(
            range(self.patch_pages, self.patch_pages + math.ceil(tokens / self.patches))
        )
        page_ids = torch.tensor(pages, dtype=torch.int32, device=self.device)
        prefix_active = [(i, p) for i, p in active if p != page]
        prefix_tokens = self.count * self.special
        prefix_pages = [p for _, p in prefix_active] + list(
            range(
                self.patch_pages,
                self.patch_pages + math.ceil(prefix_tokens / self.patches),
            )
        )
        prefix_length = len(prefix_active) * self.patches + prefix_tokens
        if self.attention_backend == "vllm":
            # These IDs originate from the cache's Python allocator, so validate
            # them before materializing the GPU table. Re-validating with
            # Tensor.item() in every one of the 24 layer calls would force two
            # host/device synchronizations per layer.
            if (
                self.partition_workspace is not None
                and prefix_length > self.partition_workspace.max_context
            ):
                raise ValueError("prefix length exceeds workspace maximum")
            required_pages = math.ceil(prefix_length / self.patches)
            if len(prefix_pages) < required_pages:
                raise ValueError("block table is shorter than the logical prefix")
            if any(
                page_id < 0 or page_id >= self.total_pages for page_id in prefix_pages
            ):
                raise ValueError("physical page ID is outside cache allocation")
        self.pending = {
            "page": page,
            "active": active,
            "written": set(),
            "kv": {},
            "page_ids": page_ids,
            "sequence_length": len(active) * self.patches + tokens,
            "prefix_page_ids": torch.tensor(
                prefix_pages, dtype=torch.int32, device=self.device
            ),
            "prefix_length": prefix_length,
        }
        if self.attention_backend == "flashinfer":
            self.wrapper.plan(
                torch.tensor(
                    [0, self.patches + self.special],
                    dtype=torch.int32,
                    device=self.device,
                ),
                torch.tensor([0, len(pages)], dtype=torch.int32, device=self.device),
                page_ids,
                torch.tensor(
                    [tokens % self.patches or self.patches],
                    dtype=torch.int32,
                    device=self.device,
                ),
                self.heads,
                self.heads,
                self.dim,
                self.patches,
                causal=False,
                pos_encoding_mode="NONE",
                q_data_type=self.dtype,
                kv_data_type=self.dtype,
            )

    def write(self, layer, k, v):
        """[patches+special, heads, dim], specials first, post-RoPE K."""
        self._validate_layer(layer)
        if self.pending is None or layer in self.pending["written"]:
            raise RuntimeError("invalid write")
        self._validate_tensor("key", k)
        self._validate_tensor("value", v)
        if self.attention_backend == "vllm":
            # The current stream keeps these tensors alive and immutable until commit.
            self.pending["kv"][layer] = (k.contiguous(), v.contiguous())
            self.pending["written"].add(layer)
            return
        target_pool = self.cpu_pool[layer] if self.offload_kv else self.pool[layer]
        page = self.pending["page"]
        for bank, x in enumerate((k, v)):
            target_pool[page, bank].copy_(x[self.special :])
            start = self.count * self.special
            done = 0
            while done < self.special:
                p, off = divmod(start + done, self.patches)
                take = min(self.special - done, self.patches - off)
                target_pool[self.patch_pages + p, bank, off : off + take].copy_(
                    x[done : done + take]
                )
                done += take
        self.pending["written"].add(layer)

    def run(self, layer, q):
        self._validate_layer(layer)
        if self.pending is None:
            raise RuntimeError("query outside append transaction")
        if layer not in self.pending["written"]:
            raise RuntimeError("query before write")
        self._validate_tensor("query", q)
        q = q.contiguous()
        pool = self.pool[layer] if not self.offload_kv else self.gpu_buf
        if self.offload_kv:
            pool_l = self.cpu_pool[layer]
            used_patch_max = max(p for _, p in self.pending["active"]) + 1
            used_spec = math.ceil((self.count + 1) * self.special / self.patches)
            pool[:used_patch_max].copy_(pool_l[:used_patch_max], non_blocking=True)
            pool[self.patch_pages : self.patch_pages + used_spec].copy_(
                pool_l[self.patch_pages : self.patch_pages + used_spec],
                non_blocking=True,
            )
        if self.attention_backend == "flashinfer":
            return self.wrapper.run(q, pool)
        if self.attention_backend == "vllm":
            key, value = self.pending["kv"][layer]
            block_table = self.pending["prefix_page_ids"]
            if self.partition_is_eligible is not None and self.partition_is_eligible(
                q,
                key,
                value,
                self.key_cache[layer],
                self.value_cache[layer],
                block_table,
                self.partition_workspace,
            ):
                self.last_attention_path = "vllm-partitioned"
                return self.partitioned_attention(
                    q,
                    key,
                    value,
                    self.key_cache[layer],
                    self.value_cache[layer],
                    block_table,
                    self.pending["prefix_length"],
                    self.partition_workspace,
                    validate_metadata=False,
                )
            self.last_attention_path = "vllm-fallback"
            output = torch.empty_like(q)
            total = self.pending["prefix_length"] + q.shape[0]
            self.vllm_attention(
                q,
                key,
                value,
                output,
                "auto",
                self.key_cache[layer],
                self.value_cache[layer],
                self.pending["prefix_page_ids"][None],
                torch.tensor([0, q.shape[0]], dtype=torch.int32, device=self.device),
                torch.tensor([total], dtype=torch.int32, device=self.device),
                total,
                q.shape[0],
                self.vllm_scale,
                self.vllm_scale,
                causal=False,
            )
            return output
        return self.attention_kernel.flash_attn_with_kvcache(
            q[None],
            pool[:, 0],
            pool[:, 1],
            cache_seqlens=torch.tensor(
                [self.pending["sequence_length"]],
                dtype=torch.int32,
                device=self.device,
            ),
            block_table=self.pending["page_ids"][None],
            causal=False,
        )[0]

    def _validate_layer(self, layer):
        if type(layer) is not int:
            raise TypeError("layer must be an integer")
        if not 0 <= layer < self.layers:
            raise ValueError("layer is outside the cache layer range")

    def _validate_tensor(self, name, tensor):
        if not torch.is_tensor(tensor):
            raise TypeError(f"{name} must be a tensor")
        expected = (self.patches + self.special, self.heads, self.dim)
        if tuple(tensor.shape) != expected:
            raise ValueError(f"{name} shape must be {expected}")
        if tensor.dtype != self.dtype:
            raise TypeError(f"{name} dtype must be {self.dtype}")
        if tensor.device != self.device:
            raise ValueError(f"{name} device must be {self.device}")

    def _write_vllm(self, layer, key, value):
        page = self.pending["page"]
        patch_slots = page * self.patches + torch.arange(
            self.patches, dtype=torch.long, device=self.device
        )
        special_start = self.patch_pages * self.patches + self.count * self.special
        special_slots = special_start + torch.arange(
            self.special, dtype=torch.long, device=self.device
        )
        slots = torch.cat((patch_slots, special_slots))
        packed_key = torch.cat((key[self.special :], key[: self.special]))
        packed_value = torch.cat((value[self.special :], value[: self.special]))
        self.vllm_paged_attention.write_to_paged_cache(
            packed_key,
            packed_value,
            self.key_cache[layer],
            self.value_cache[layer],
            slots,
            "auto",
            self.vllm_scale,
            self.vllm_scale,
            False,
        )

    def commit(self):
        if self.pending is None or self.pending["written"] != set(range(self.layers)):
            raise RuntimeError("incomplete append")
        if self.attention_backend == "vllm":
            for layer, (key, value) in self.pending["kv"].items():
                self._write_vllm(layer, key, value)
        page = self.free.pop()
        assert page == self.pending["page"]
        self.active.append((self.count, page))
        self.count += 1
        while len(self.active) > self.scale + self.window:
            _index, page = self.active[self.scale]
            del self.active[self.scale]
            self.free.append(page)
        self.pending = None

    def rollback(self):
        # Writes affected only a free patch page and invisible special tail slots.
        self.pending = None
