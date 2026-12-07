# Copyright 2026 The Robbyant Team Authors. All rights reserved.

"""Run LingBot-Map2 pure causal streaming inference on an ordered RGB sequence."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch

from ..models import load_model
from .checkpoint import CheckpointConfig, checkpoint_paths
from .load_fn import image_paths, load_images, uniform_keyframe_ids


def write_manifest(path, metadata):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def _prefetch_images(paths, decoder, width, height, *, pin_memory=False):
    """Keep one ordered decode in flight while the current frame is processed."""
    paths = iter(paths)
    first = next(paths, None)
    if first is None:
        return

    def decode(path):
        image = load_images([path], width, height)
        return image.pin_memory() if pin_memory else image

    pending = decoder.submit(decode, first)
    for path in paths:
        image = pending.result()
        pending = decoder.submit(decode, path)
        yield image
    yield pending.result()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint", required=True, help="published pure causal model-only .pt"
    )
    parser.add_argument("--config", help="matching JSON; defaults to <checkpoint>.json")
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--images", help="PNG/JPEG folder, natural filename order")
    inputs.add_argument("--image-list", help="ordered JSON list of image paths")
    parser.add_argument("--output", required=True, help="new output directory")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--attention-backend",
        choices=("auto", "flashinfer", "aiter", "vllm", "triton", "reference"),
        default="auto",
        help="paged online attention backend (auto: AITER on ROCm, FlashInfer on CUDA)",
    )
    parser.add_argument("--width", type=int)
    parser.add_argument("--height", type=int)
    parser.add_argument(
        "--keyframe-interval",
        type=int,
        help="persistent-frame interval after the prefix; default: ceil(N/320)",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        help="committed temporal capacity; defaults to checkpoint configuration",
    )
    parser.add_argument("--depth", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--compile", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument(
        "--hip-graph",
        action="store_true",
        help="capture the Triton aggregation path for the MI300X streaming geometry",
    )
    parser.add_argument(
        "--backbone-bf16",
        action="store_true",
        help="store the autocast backbone Linear and Conv2d weights in BF16",
    )
    parser.add_argument(
        "--prefetch-images",
        action="store_true",
        help="decode the next image on one worker while the GPU processes the current frame",
    )
    parser.add_argument(
        "--mi300x-fast",
        action="store_true",
        help="enable the MI300X profile with INT8 camera weights and FP32 math outside the weight quantization",
    )
    args = parser.parse_args(argv)
    if args.mi300x_fast and not args.hip_graph:
        parser.error("--mi300x-fast requires --hip-graph")
    if args.hip_graph and args.attention_backend != "triton":
        parser.error("--hip-graph requires --attention-backend triton")
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(f"choose a new output directory: {output}")
    paths = image_paths(args.images, args.image_list)
    checkpoint, config = checkpoint_paths(args.checkpoint, args.config)
    spec = CheckpointConfig.read(config)
    try:
        keyframes = uniform_keyframe_ids(
            len(paths), prefix=spec.scale_frames, interval=args.keyframe_interval
        )
        persistent = set(keyframes)
        capacity = spec.max_frames if args.max_frames is None else args.max_frames
        required = len(keyframes) + int(len(paths) - 1 not in persistent)
        if capacity < required:
            raise ValueError(
                f"--max-frames must be at least {required} for this keyframe plan"
            )
    except ValueError as error:
        parser.error(str(error))
    torch.manual_seed(42)
    model = load_model(
        checkpoint,
        config=config,
        device=args.device,
        depth=args.depth,
        width=args.width,
        height=args.height,
        compile=args.compile and args.attention_backend != "triton",
        max_frames=args.max_frames,
        attention_backend=args.attention_backend,
        **({"mi300x_fast": True} if args.mi300x_fast else {}),
        **({"backbone_bf16": True} if args.backbone_bf16 else {}),
    )
    if args.compile and args.attention_backend == "triton":
        model.compile(mode="default")
    output.mkdir(parents=True, exist_ok=False)
    metadata = dict(
        model.metadata,
        status="running",
        input_count=len(paths),
        image_paths=[str(p) for p in paths],
        persistent_raw_ids=keyframes,
        keyframe_policy="Uniform320"
        if args.keyframe_interval is None
        else "fixed_interval",
        keyframe_interval=args.keyframe_interval or (len(paths) + 319) // 320,
        input_wh=[model.width, model.height],
        pose_convention="C2W",
        scene_scale="arbitrary",
        completed_outputs=[],
    )
    if args.hip_graph:
        metadata["hip_graph_requested"] = True
    if args.prefetch_images:
        metadata["image_prefetch"] = True
    manifest = output / "manifest.json"
    write_manifest(manifest, metadata)
    try:
        if args.compile and len(paths) > model.config.scale_frames:
            model.warmup(paths[: min(model.config.scale_frames + 2, capacity)])
            metadata["warmup"] = model.metadata["last_warmup"]
        stream_options = {"hip_graph": True} if args.hip_graph else {}
        executor = ThreadPoolExecutor(1) if args.prefetch_images else nullcontext()
        with executor as decoder, model.create_stream(**stream_options) as stream:
            written = 0
            arrivals = (
                _prefetch_images(
                    paths,
                    decoder,
                    model.width,
                    model.height,
                    pin_memory=args.mi300x_fast,
                )
                if decoder is not None
                else paths
            )
            for raw_id, image in enumerate(arrivals):
                prediction = stream.online(image, persistent=raw_id in persistent)
                if prediction is None:
                    continue
                count = len(prediction["poses_c2w"])
                expected = spec.scale_frames if written == 0 else 1
                if count != expected or written + count != raw_id + 1:
                    raise RuntimeError("prediction coverage differs from input order")
                prediction["raw_indices"] = np.arange(written, written + count)
                relative = f"{written:06d}_{written + count:06d}.npz"
                np.savez(output / relative, **prediction)
                written += count
                metadata["completed_outputs"].append(relative)
                # Avoid rewriting the full input/output lists on every arrival.
                write_manifest(
                    output / "progress.json",
                    {"written_frames": written, "last_output": relative},
                )
                print(f"Saved {relative}", flush=True)
            if written != len(paths):
                raise RuntimeError("incomplete output coverage")
    except BaseException as error:
        metadata.update(status="failed", error=f"{type(error).__name__}: {error}")
        write_manifest(manifest, metadata)
        raise
    if args.mi300x_fast:
        metadata["mi300x_fast_active"] = model.metadata.get("mi300x_fast_active", False)
        metadata["camera_trunk_weights"] = model.metadata.get(
            "camera_trunk_weights", "fp32"
        )
    metadata["attention_backend_resolved"] = model.metadata[
        "attention_backend_resolved"
    ]
    if args.hip_graph:
        metadata["hip_graph_active"] = model.metadata.get("hip_graph_active", False)
    metadata["status"] = "complete"
    write_manifest(manifest, metadata)


if __name__ == "__main__":
    main()
