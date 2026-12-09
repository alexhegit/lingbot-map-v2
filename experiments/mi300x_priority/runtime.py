"""The encoder and graph preparation used by the frozen MI300X benchmark."""
import functools
import inspect
import sys
import textwrap
import types

import torch

from lingbot_map2.aggregator import stream as stream_module


class EncoderGroup(torch.nn.Module):
    def __init__(self, blocks):
        super().__init__()
        self.blocks = torch.nn.ModuleList(blocks)

    def forward(self, tokens, rope):
        for block in self.blocks:
            tokens = block(tokens, rope)
        return tokens


def install_compile(model):
    agg = model._native.aggregator
    blocks = list(agg.patch_embed.blocks)
    uncompiled = [block.forward for block in blocks]
    model.compile(mode="default")
    for block, original in zip(blocks, uncompiled, strict=True):
        block.forward = original
    groups = []
    for start in range(0, len(blocks), 4):
        group = EncoderGroup(blocks[start:start + 4])
        group.forward = torch.compile(group.forward, mode="default")
        groups.append(group)
    agg.patch_embed.blocks = torch.nn.ModuleList(groups)

    replay = textwrap.dedent(inspect.getsource(stream_module.Stream._replay_aggregation))
    original_copy = """        control[: len(control_values)].copy_(
            torch.tensor(control_values, dtype=torch.int32)
        )"""
    pinned_copy = """        host = getattr(self, "_host_graph_control", None)
        if host is None:
            host = torch.empty(control.numel(), dtype=torch.int32, pin_memory=True)
            self._host_graph_control = host
        host_view = host[: len(control_values)]
        host_view.numpy()[:] = control_values
        control[: len(control_values)].copy_(host_view, non_blocking=True)"""
    rgb_copy = """    static_image.copy_(
        images, non_blocking=self._fast_camera_graph and images.is_pinned()
    )"""
    rgb_guard = "    if self.model._native.aggregator._external_patch_encoder.feature is None:\n"
    if replay.count(original_copy) != 1 or replay.count(rgb_copy) != 1:
        raise RuntimeError("Unexpected streaming graph source for the frozen build")
    replay = replay.replace(original_copy, pinned_copy)
    replay = replay.replace(rgb_copy, rgb_guard + textwrap.indent(rgb_copy, "    "))
    scope = dict(vars(stream_module))
    exec(compile(replay, "<pinned_control_copy>", "exec"), scope)
    stream_module.Stream._replay_aggregation = scope["_replay_aggregation"]


class SingleFrameEncoder:
    def __init__(self, model):
        self.model = model
        self.aggregator = model._native.aggregator
        self.encoder = self.aggregator.patch_embed
        self.plain_forward = self.encoder.forward
        self.feature = None
        self.graph = None
        self.inputs = None

        def forward(images, *args, **kwargs):
            if self.feature is not None and images.shape[0] == 1 and not args and not kwargs:
                return {"x_norm_patchtokens": self.feature}
            return self.plain_forward(images, *args, **kwargs)

        self.encoder.forward = forward

    def _encode(self):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            mean = self.aggregator._resnet_mean.view(1, 3, 1, 1)
            std = self.aggregator._resnet_std.view(1, 3, 1, 1)
            pixels = (self.inputs - mean) / std
            assert pixels.shape[0] == 1 and pixels.stride(1) == 1
            # The singleton batch stride selects the original convolution layout.
            pixels = pixels.as_strided(pixels.shape, (pixels.stride(3), *pixels.stride()[1:]))
            output = self.plain_forward(pixels)
        return output["x_norm_patchtokens"] if isinstance(output, dict) else output

    @torch.inference_mode()
    def preprocess(self, image):
        self.feature = None
        if self.inputs is None:
            self.inputs = torch.empty(
                (1, 3, self.model.height, self.model.width), device=self.model.device,
                dtype=torch.float32, memory_format=torch.channels_last,
            )
        self.inputs[0].copy_(image.reshape(3, self.model.height, self.model.width), non_blocking=True)
        if self.graph is None:
            current = torch.cuda.current_stream(self.model.device)
            self.capture_stream = torch.cuda.Stream(device=self.model.device)
            self.capture_stream.wait_stream(current)
            with torch.cuda.stream(self.capture_stream):
                self._encode()
            current.wait_stream(self.capture_stream)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=self.capture_stream):
                self.encoded = self._encode()
            self.static = torch.empty_like(self.encoded[:1])
        self.graph.replay()

    @torch.inference_mode()
    def select(self):
        self.static.copy_(self.encoded[:1])
        self.feature = self.static


def install_external_encoder(model, encoder, park):
    agg = model._native.aggregator
    method = textwrap.dedent(inspect.getsource(type(agg).embed))
    before = (
        "    pixels = ((images - self._resnet_mean) / self._resnet_std).view(\n"
        "        frames, 3, height, width\n    )"
    )
    after = """    if self._external_patch_encoder.feature is None:
        pixels = ((images - self._resnet_mean) / self._resnet_std).view(frames, 3, height, width)
    else:
        pixels = images.view(frames, 3, height, width)"""
    if method.count(before) != 1:
        raise RuntimeError("Unexpected encoder embed source for the frozen build")
    scope = dict(vars(sys.modules[type(agg).__module__]))
    exec(compile(method.replace(before, after), "<external_patch_encoder_embed>", "exec"), scope)
    agg._external_patch_encoder = encoder
    agg.embed = types.MethodType(scope["embed"], agg)

    def paced(fn):
        @functools.wraps(fn)
        def run(*args, **kwargs):
            result = fn(*args, **kwargs)
            if torch.cuda.is_current_stream_capturing():
                park(200, torch.cuda.current_stream())
            return result
        return run

    for group in encoder.encoder.blocks[:-1]:
        group.forward = paced(group.forward)
