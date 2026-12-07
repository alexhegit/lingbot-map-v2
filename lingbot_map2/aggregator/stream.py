# Copyright 2026 The Robbyant Team Authors. All rights reserved.

"""Online streaming with a transactional paged KV cache."""

import numpy as np
import torch
from torch.nn import functional as F

from ..layers.flashinfer_cache import PagedKVCache
from ..layers.rope import apply_rotary_emb, apply_rotary_emb_components
from ..utils.pose_enc import decode_predictions
from .base import finish_global, join_images, pack_tokens, unpack_tokens


def prepare_global(block, tokens, rope, *, natural_tokens=False):
    _batch, frames, patches, _channels = tokens.shape
    if natural_tokens:
        packed = tokens.flatten(1, 2)
        frequencies = rope
    else:
        packed = pack_tokens(tokens, 5)
        frequencies = pack_tokens(rope.reshape(1, 1, frames, patches, -1), 5)
    query, key, value = block.attn.project(block.norm1(packed))
    rotate = apply_rotary_emb_components if natural_tokens else apply_rotary_emb
    return (
        packed,
        rotate(query, frequencies),
        rotate(key, frequencies),
        value,
    )


class Stream:
    """One stream owns one model. Only persistent arrivals advance its clock."""

    def __init__(
        self,
        model,
        *,
        output_device="cpu",
        offload_kv=False,
        depth_chunk_size=None,
        hip_graph=False,
    ):
        self.model = model
        self.output_device = model._output_device(output_device)
        self._offload_kv = bool(offload_kv)
        self._depth_chunk_size = depth_chunk_size
        self._pending = []
        self._count = 0
        self._paged = None
        self._camera = None
        self._closed = False
        self._hip_graph = hip_graph
        self._graph = None

    @property
    def frame_count(self):
        return self._count + len(self._pending)

    @property
    def ready(self):
        return self._count >= self.model.config.scale_frames

    def _check(self):
        if self._closed or self.model._stream is not self:
            raise RuntimeError("stream is closed or no longer owns this model")
        if self.model._native.training:
            raise RuntimeError("model must remain in eval mode")

    def _create_paged_cache(self, prefix_kv, patches, device):
        key = prefix_kv[0][0]
        pool = PagedKVCache(
            layers=len(prefix_kv),
            heads=key.shape[1],
            dim=key.shape[-1],
            patches=patches - 5,
            scale=self.model.config.scale_frames,
            window=self.model.config.sliding_window,
            capacity=self.model.config.max_frames,
            device=device,
            offload_kv=self._offload_kv,
            attention_backend=self.model.attention_backend,
        )
        return pool

    @torch.inference_mode()
    def online(self, frame, *, persistent=True):
        self._check()
        if not persistent and not self.ready:
            raise ValueError("the initialization prefix must be persistent")
        if self.frame_count >= self.model.config.max_frames:
            raise ValueError("committed temporal capacity reached; start a new stream")
        if self.model._compiled is not None:
            torch.compiler.cudagraph_mark_step_begin()
        try:
            return self._online(frame, persistent=persistent)
        finally:
            if self._paged is not None:
                self._paged.rollback()

    def _online(self, frame, *, persistent):
        image = self.model.prepare(frame)
        if image.shape[1] != 1:
            raise ValueError("online accepts exactly one frame per call")
        image = image.detach().to(self.model.device, copy=True)
        if not self.ready and len(self._pending) + 1 < self.model.config.scale_frames:
            self._pending.append(image)
            return None
        images = join_images([*self._pending, image])
        count, height, width = images.shape[1], *images.shape[-2:]
        native = self.model._native
        needed = {4, 11, 17, 23} if native.depth_head is not None else {23}
        graph_depth = None
        if self._paged is not None:
            self._paged.begin()
        if (
            self._hip_graph
            and self._paged is not None
            and self._paged.attention_backend == "triton"
        ):
            features, graph_depth = self._replay_aggregation(images, needed)
            prefix_kv = []
        else:
            features, prefix_kv = self._aggregate(images, needed)
        with torch.autocast("cuda", enabled=False):
            poses, camera = native.camera_head(features[23].float(), self._camera)
            output = {"pose_enc": poses}
            if native.depth_head is not None:
                depth, confidence = (
                    self._depth_predictions(native.depth_head, features, images)
                    if graph_depth is None
                    else graph_depth
                )
                output.update(depth=depth, depth_conf=confidence)
        result = decode_predictions(
            output, (height, width), output_device=self.output_device
        )
        del features, output, poses
        result["frame_indices"] = (
            np.arange(self._count, self._count + count)
            if self.output_device.type == "cpu"
            else torch.arange(
                self._count, self._count + count, device=self.output_device
            )
        )
        if not persistent:
            return result
        pool = self._paged
        if pool is None:
            pool = self._create_paged_cache(
                prefix_kv, prefix_kv[0][0].shape[-2], images.device
            )
            for index in range(count):
                pool.begin()
                for layer in range(len(prefix_kv)):
                    key, value = prefix_kv[layer]
                    pool.write(
                        layer,
                        key[0, :, index].transpose(0, 1).to(pool.dtype),
                        value[0, :, index].transpose(0, 1).to(pool.dtype),
                    )
                    if index == count - 1:
                        prefix_kv[layer] = None
                pool.commit()
            prefix_kv.clear()
        else:
            pool.commit()
        self._paged = pool
        self.model.metadata["attention_backend_resolved"] = pool.attention_backend
        self._camera = camera
        self._count += count
        self._pending.clear()
        return result

    def _depth_predictions(self, head, features, images):
        kwargs = {}
        if self._depth_chunk_size is not None:
            kwargs["frames_chunk_size"] = self._depth_chunk_size
        return head(
            [features[i].float() for i in (4, 11, 17, 23)],
            images=images.float(),
            patch_start_idx=5,
            **kwargs,
        )

    def _aggregate(self, images, needed, graph_inputs=None):
        count = images.shape[1]
        agg = self.model._native.aggregator
        features, prefix_kv = {}, []
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=images.is_cuda):
            if graph_inputs is None:
                tokens, spatial, temporal = agg.embed(images, self._count)
            else:
                tokens, spatial, temporal = agg.embed(
                    images, 1, temporal=graph_inputs[2]
                )
            patches, channels = tokens.shape[-2:]
            if graph_inputs is not None:
                spatial = agg.rope.phases(spatial, agg.frame_blocks[0].attn.head_dim)
            natural_tokens = graph_inputs is not None
            prepare_options = {"natural_tokens": True} if natural_tokens else {}
            for layer, block in enumerate(agg.global_blocks):
                frame_tokens = agg.frame_blocks[layer](
                    tokens.reshape(count, patches, channels), pos=spatial
                ).reshape(1, count, patches, channels)
                compiled = self.model._compiled
                if compiled is None:
                    packed, query, key, value = prepare_global(
                        block, frame_tokens, temporal, **prepare_options
                    )
                else:
                    packed, query, key, value = compiled[layer][0](
                        frame_tokens, temporal, **prepare_options
                    )
                if self._paged is None:
                    output = F.scaled_dot_product_attention(query, key, value)
                    output = output[0].transpose(0, 1)
                    k_unpacked = unpack_tokens(key, count, patches, 5)
                    v_unpacked = unpack_tokens(value, count, patches, 5)
                    if self._offload_kv:
                        k_unpacked = k_unpacked.to(device="cpu", dtype=torch.bfloat16)
                        v_unpacked = v_unpacked.to(device="cpu", dtype=torch.bfloat16)
                    prefix_kv.append((k_unpacked, v_unpacked))
                elif graph_inputs is not None:
                    page_ids, meta, _ = graph_inputs
                    query = query[0].transpose(0, 1)
                    output = self._paged.attention_kernel.run_graph(
                        query.to(self._paged.dtype),
                        key[0].to(self._paged.dtype),
                        value[0].to(self._paged.dtype),
                        self._paged.pool[layer],
                        page_ids,
                        meta,
                        **({"specials_first": True} if natural_tokens else {}),
                    )
                else:
                    dtype = self._paged.dtype
                    natural_key = unpack_tokens(key, 1, patches, 5)[0, :, 0].transpose(
                        0, 1
                    )
                    natural_value = unpack_tokens(value, 1, patches, 5)[
                        0, :, 0
                    ].transpose(0, 1)
                    self._paged.write(
                        layer, natural_key.to(dtype), natural_value.to(dtype)
                    )
                    output = self._paged.run(layer, query[0].transpose(0, 1).to(dtype))
                tokens = (
                    finish_global(block, packed, output)
                    if compiled is None
                    else compiled[layer][1](packed, output)
                )
                if natural_tokens:
                    tokens = tokens.reshape(1, count, patches, channels)
                else:
                    tokens = unpack_tokens(tokens, count, patches, 5)
                if layer in needed:
                    features[layer] = torch.cat((frame_tokens, tokens), dim=-1)
        return features, prefix_kv

    def _replay_aggregation(self, images, needed):
        pool = self._paged
        pending = pool.pending
        agg = self.model._native.aggregator
        height, width = images.shape[-2:]
        if self._graph is None:
            temporal = agg.rope3d(
                1,
                height // 16,
                width // 16,
                5,
                device=images.device,
                f_start=self._count,
                f_end=self._count + 1,
            )
        if self._graph is None:
            static_image = torch.empty_like(images)
            pages = torch.empty(
                pool.total_pages, dtype=torch.int32, device=images.device
            )
            meta = torch.empty(4, dtype=torch.int32, device=images.device)
            static_temporal = torch.empty_like(temporal)
        else:
            graph, static_image, pages, meta, static_temporal, features, depth = (
                self._graph
            )

        static_image.copy_(images)
        pages[: pending["page_count"]].copy_(pending["page_ids"])
        meta.copy_(
            torch.tensor(
                [
                    pending["page_count"],
                    pending["last_len"],
                    pending["page"],
                    pool.patch_pages * pool.patches + pool.count * pool.special,
                ],
                dtype=torch.int32,
            )
        )
        if self._graph is not None:
            # Only time changes between frames. Spatial phases are fixed at capture.
            temporal_dim = agg.rope3d.fhw_dim[0] // 2
            static_temporal[..., :temporal_dim].copy_(
                agg.rope3d.freqs[self._count, :temporal_dim]
            )
        else:
            static_temporal.copy_(temporal)
        if self._graph is None:
            inputs = (pages, meta, static_temporal)
            head = self.model._native.depth_head
            # Returning GPU outputs would alias the graph buffers on the next frame.
            capture_depth = head is not None and self.output_device.type == "cpu"

            def build():
                f, _ = self._aggregate(static_image, needed, inputs)
                with torch.autocast("cuda", enabled=False):
                    depth = (
                        self._depth_predictions(head, f, static_image)
                        if capture_depth
                        else None
                    )
                return f, depth

            # Load Triton kernels and warm the ROCm handles on the capture stream.
            current = torch.cuda.current_stream(images.device)
            capture = torch.cuda.Stream(device=images.device)
            capture.wait_stream(current)
            with torch.cuda.stream(capture):
                build()
            current.wait_stream(capture)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=capture):
                features, depth = build()
            self._graph = (
                graph,
                static_image,
                pages,
                meta,
                static_temporal,
                features,
                depth,
            )
            self.model.metadata["hip_graph_active"] = True
        graph.replay()
        pending["written"].update(range(pool.layers))
        return features, depth

    def close(self):
        if self._closed:
            return
        self._graph = None
        self._paged = self._camera = None
        self._pending.clear()
        self._closed = True
        if self.model._stream is self:
            self.model._stream = None

    def __enter__(self):
        self._check()
        return self

    def __exit__(self, *_exception):
        self.close()
