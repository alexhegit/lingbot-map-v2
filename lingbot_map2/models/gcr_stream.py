# Copyright 2026 The Robbyant Team Authors. All rights reserved.

"""Public API for the pure causal LingBot-Map2 streaming release."""

import importlib.metadata
import importlib.util
from dataclasses import replace
from functools import partial
from pathlib import Path

import numpy as np
import torch

from ..utils.checkpoint import resolve_checkpoint
from ..utils.compilation import _cached_depth_position, _cached_encoder_rope
from ..utils.load_fn import cover_resize, load_images

_ATTENTION_BACKENDS = frozenset(
    {"auto", "flashinfer", "aiter", "vllm", "triton", "reference"}
)


def _validate_attention_backend(attention_backend):
    if attention_backend not in _ATTENTION_BACKENDS:
        raise ValueError(
            f"attention_backend must be one of {sorted(_ATTENTION_BACKENDS)}"
        )


def _preflight_attention_backend(attention_backend):
    rocm = torch.version.hip is not None
    resolved = attention_backend
    if resolved == "auto":
        resolved = "aiter" if rocm else "flashinfer"
    if resolved == "aiter":
        if not rocm:
            raise RuntimeError("the aiter backend requires ROCm PyTorch")
        if importlib.util.find_spec("kernels") is None:
            prefix = "auto resolved to aiter; " if attention_backend == "auto" else ""
            raise RuntimeError(
                prefix + "aiter requires the Hugging Face kernels package; install "
                "the `kernels` package before loading the model"
            )
    elif resolved == "vllm":
        if not rocm:
            raise RuntimeError("the vllm backend requires ROCm PyTorch")
        if importlib.util.find_spec("vllm") is None:
            raise RuntimeError(
                "vllm requires the ROCm vLLM package; install a ROCm-compatible "
                "vLLM build before loading the model"
            )
    elif resolved == "triton":
        if not rocm or importlib.util.find_spec("triton") is None:
            raise RuntimeError("the triton backend requires ROCm PyTorch and Triton")
    elif resolved == "flashinfer" and importlib.util.find_spec("flashinfer") is None:
        raise RuntimeError(
            "flashinfer requires FlashInfer; install `flashinfer-python` before "
            "loading the model"
        )
    return resolved


def runtime_package_versions(resolved_backend):
    """Return only packages applicable to the resolved attention runtime."""
    versions = {name: importlib.metadata.version(name) for name in ("torch", "numpy")}
    packages = {"flashinfer": "flashinfer-python", "aiter": "kernels", "vllm": "vllm"}
    if resolved_backend in packages:
        package = packages[resolved_backend]
        versions[package] = importlib.metadata.version(package)
    elif resolved_backend == "triton":
        import triton

        versions["triton"] = triton.__version__
    return versions


class GCRStream:
    """Online reconstruction model with one active stream."""

    def __init__(
        self,
        native,
        config,
        metadata=None,
        *,
        width=None,
        height=None,
        attention_backend="auto",
        mi300x_fast=False,
    ):
        _validate_attention_backend(attention_backend)
        self._native = native
        self.config = config
        self.metadata = metadata or {}
        self.width = config.width if width is None else width
        self.height = config.height if height is None else height
        self.attention_backend = _preflight_attention_backend(attention_backend)
        self._mi300x_fast = mi300x_fast
        self.metadata.update(
            attention_backend_requested=attention_backend,
            attention_backend_resolved=self.attention_backend,
            versions=runtime_package_versions(self.attention_backend),
        )
        if any(
            type(x) is not int or x <= 0 or x % 16 for x in (self.width, self.height)
        ):
            raise ValueError("width and height must be positive multiples of 16")
        self._stream = None
        self._compiled = None
        self._compile_mode = None

    @property
    def device(self):
        return next(self._native.parameters()).device

    def prepare(self, frames):
        """Paths, one uint8 HWC RGB array, or already preprocessed float32 CHW tensors.

        Tensors must already have the configured geometry. No implicit resize,
        range conversion, EXIF rotation or layout conversion is applied to them.
        """
        if isinstance(frames, (str, Path)):
            frames = [frames]
        if isinstance(frames, np.ndarray):
            if frames.dtype != np.uint8 or frames.ndim != 3 or frames.shape[-1] != 3:
                raise ValueError("array input must be one uint8 HWC RGB frame")
            rgb = cover_resize(frames.astype(np.float32), (self.width, self.height))
            frames = (torch.from_numpy(rgb).permute(2, 0, 1).float() / 255)[None, None]
        elif not torch.is_tensor(frames):
            frames = load_images(list(frames), self.width, self.height)
        if frames.ndim == 3:
            frames = frames[None, None]
        elif frames.ndim == 4:
            frames = frames[None]
        if (
            frames.ndim != 5
            or frames.shape[0] != 1
            or frames.shape[2] != 3
            or tuple(frames.shape[-2:]) != (self.height, self.width)
            or frames.shape[1] == 0
            or frames.dtype != torch.float32
        ):
            raise ValueError(
                "expected float32 [1, N, 3, height, width] at configured geometry"
            )
        if self._mi300x_fast and frames.device.type == "cpu":
            # Reductions propagate NaN, and both infinity signs fail the range check.
            values = frames.detach().numpy()
            valid = values.min() >= np.float32(-1e-6) and values.max() <= np.float32(
                1 + 1e-6
            )
        else:
            valid = (
                torch.isfinite(frames).all()
                & (frames.min() >= -1e-6)
                & (frames.max() <= 1 + 1e-6)
            )
        if not bool(valid):
            raise ValueError("expected finite RGB in [0, 1]")
        return frames

    def _output_device(self, output_device):
        target = self.device if output_device is None else torch.device(output_device)
        if (
            target.type == "cuda"
            and target.index is None
            and self.device.type == "cuda"
        ):
            target = self.device
        if target.type != "cpu" and target != self.device:
            raise ValueError("output_device must be cpu or the model device")
        return target

    def compile(self, *, mode="reduce-overhead"):
        """Compile pure streaming compute; page transactions remain explicit."""
        if self._stream is not None:
            raise RuntimeError("close the active stream before enabling compilation")
        if self.device.type != "cuda":
            raise ValueError("compilation requires a CUDA model")
        if self._compiled is not None:
            return self
        from ..aggregator.base import finish_global
        from ..aggregator.stream import prepare_global

        agg = self._native.aggregator
        for block in [*agg.frame_blocks, *agg.patch_embed.blocks]:
            block.forward = torch.compile(block.forward, mode=mode)
        for block in self._native.camera_head.trunk:
            block._compiled_forward = torch.compile(
                block._forward_tensor,
                mode="max-autotune-no-cudagraphs",
                dynamic=True,
            )
        if agg.patch_embed.rope_embed is not None:
            rope = agg.patch_embed.rope_embed
            rope.forward = _cached_encoder_rope(rope)
        if self._native.depth_head is not None:
            head = self._native.depth_head
            head._apply_pos_embed = _cached_depth_position(head)
            head._forward_impl = torch.compile(
                head._forward_impl,
                mode="max-autotune-no-cudagraphs",
                dynamic=False,
            )
        self._compiled = [
            (
                torch.compile(partial(prepare_global, block), mode=mode),
                torch.compile(partial(finish_global, block), mode=mode),
            )
            for block in agg.global_blocks
        ]
        self._compile_mode = mode
        self.metadata["compile"] = (
            "reduce-overhead; lazy shape-dependent capture"
            if mode == "reduce-overhead"
            else f"{mode}; lazy shape-dependent compilation"
        )
        return self

    def create_stream(
        self,
        *,
        output_device="cpu",
        offload_kv=False,
        depth_chunk_size=None,
        hip_graph=False,
    ):
        from ..aggregator.stream import Stream

        if self._stream is not None:
            raise RuntimeError("close the active stream before creating another")
        if hip_graph and (
            self.attention_backend != "triton"
            or self._compile_mode not in (None, "default", "max-autotune-no-cudagraphs")
            or offload_kv
        ):
            raise ValueError(
                "HIP graph replay requires Triton without KV offload or "
                "Inductor-managed graphs"
            )
        stream = Stream(
            self,
            output_device=output_device,
            hip_graph=hip_graph,
            offload_kv=offload_kv,
            depth_chunk_size=depth_chunk_size,
        )
        self._stream = stream
        if self._mi300x_fast:
            self.metadata.update(mi300x_fast_active=False, camera_trunk_weights="fp32")
        if hip_graph:
            self.metadata["hip_graph_active"] = False
        else:
            self.metadata.pop("hip_graph_active", None)
        return stream

    def warmup(self, frames, *, output_device="cpu", depth_chunk_size=None):
        """Use disposable streams on real geometry before measuring throughput."""
        if self._stream is not None:
            raise RuntimeError("close the active stream before warmup")
        images = self.prepare(frames).to(self.device)
        if not self.config.scale_frames < images.shape[1] <= self.config.max_frames:
            raise ValueError(
                "warmup needs the full prefix plus at least one online frame"
            )
        passes = 3 if self._compiled is not None else 1
        for _ in range(passes):
            with self.create_stream(
                output_device=output_device, depth_chunk_size=depth_chunk_size
            ) as stream:
                for frame in images[0]:
                    stream.online(frame)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        self.metadata["last_warmup"] = {
            "frames": images.shape[1],
            "passes": passes,
            "input_wh": [self.width, self.height],
        }


def load_model(
    checkpoint,
    *,
    config=None,
    device="cuda:0",
    depth=True,
    width=None,
    height=None,
    compile=True,
    max_frames=None,
    backbone_bf16=False,
    attention_backend="auto",
    mi300x_fast=False,
):
    """Load the published causal weights/config pair. No default weights exist."""
    _validate_attention_backend(attention_backend)
    _preflight_attention_backend(attention_backend)
    path, spec, config_path = resolve_checkpoint(checkpoint, config)
    target = torch.device(device)
    if target.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("streaming inference requires a BF16-capable CUDA GPU")
    with torch.cuda.device(target):
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("this model requires BF16 support")
    for value in (width, height):
        if value is not None and (type(value) is not int or value <= 0 or value % 16):
            raise ValueError("width and height must be positive multiples of 16")
    from .gcr_base import NativeModel

    capacity = spec.max_frames if max_frames is None else max_frames
    if type(capacity) is not int or capacity < spec.scale_frames:
        raise ValueError("max_frames must accommodate the initialization prefix")
    native = NativeModel(spec.spatial_rope, max_frames=capacity)
    # Only model-only tensor exports are supported; never unpickle training objects.
    checkpoint_data = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    if not isinstance(checkpoint_data, dict):
        raise ValueError("expected a model state dictionary or a model-only export")
    if checkpoint_data.get("training_mode", "causal") != "causal":
        raise ValueError("checkpoint metadata contradicts the causal configuration")
    state = checkpoint_data.get("model", checkpoint_data)
    native.load_state_dict(state, strict=True)
    del state, checkpoint_data
    # Audit every head before applying an explicitly requested pose-only option.
    if not depth:
        native.depth_head = None
    if backbone_bf16:
        # Cast only Linear/Conv2d backbone weights to BF16 before moving to GPU:
        # autocast already executes these ops in BF16 while keeping norms/RoPE/heads in FP32.
        for module in native.aggregator.modules():
            if isinstance(module, (torch.nn.Linear, torch.nn.Conv2d)):
                module.to(dtype=torch.bfloat16)
    native.eval().to(target)
    metadata = {
        "release": "LingBot-Map2 Streaming (causal-only)",
        "checkpoint_sha256": spec.sha256,
        "checkpoint_config": spec.to_dict(),
        "checkpoint_config_path": str(config_path),
        "temporal_capacity": capacity,
        "depth_enabled": depth,
        "attention": (
            "SDPA initialization/frame attention; selectable paged online backend"
        ),
        "precision": (
            "BF16 backbone Linear/Conv2d weights; FP32 norms, Camera4 and DPT"
            if backbone_bf16
            else "BF16 backbone; FP32 Camera4 and DPT"
        ),
        "compile": False,
    }
    if mi300x_fast:
        props = torch.cuda.get_device_properties(target)
        if (
            attention_backend != "triton"
            or not props.gcnArchName.startswith("gfx942")
            or torch.get_default_dtype() != torch.float32
        ):
            raise ValueError(
                "mi300x_fast requires gfx942, Triton, and FP32 default dtype"
            )
        if native.depth_head is not None:
            native.depth_head.to(memory_format=torch.channels_last)
        metadata["mi300x_fast_requested"] = True

    model = GCRStream(
        native,
        replace(spec, max_frames=capacity),
        metadata,
        width=width,
        height=height,
        attention_backend=attention_backend,
        mi300x_fast=mi300x_fast,
    )
    return model.compile() if compile else model
