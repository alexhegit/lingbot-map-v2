"""Replay a single sequence with the frozen 512×288, 64-frame configuration."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import ctypes
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
import torch
from lingbot_map2.aggregator import stream as stream_module
from lingbot_map2.layers import rocm_paged_attention
from lingbot_map2.models.gcr_stream import load_model
from lingbot_map2.utils.load_fn import load_images

from paged_rne_scale_before_v import PagedAttention, _partition
from priority import inspect_code
from runtime import SingleFrameEncoder, install_compile, install_external_encoder


class FrozenAttention(PagedAttention):
    def __init__(self, capacity, device):
        super().__init__(
            capacity, device, block_m=128, block_n=64, stages=1,
            warps=4, waves=3, part_pages=4, kpack=1, matrix=0,
            merge_rows=8, merge_warps=4,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--scene", choices=("courthouse", "university"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pacer", type=Path, required=True)
    parser.add_argument("--code-stage", choices=("vanilla", "priority"), required=True)
    parser.add_argument("--code-manifest", type=Path)
    parser.add_argument("--build-frames", type=int)
    args = parser.parse_args()
    if args.code_stage == "priority" and args.code_manifest is None:
        parser.error("--code-manifest is required to validate a priority replay")
    cfg = json.loads((args.checkpoint_dir / "config.json").read_text())
    geometry = {k: cfg[k] for k in ("width", "height", "sliding_window")}
    assert geometry == dict(width=512, height=288, sliding_window=64), geometry
    paths = sorted(p for p in (args.input_root / args.scene).iterdir()
                   if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    required = {"courthouse": 286, "university": 324}[args.scene]
    assert len(paths) == required, (args.scene, len(paths))
    if args.build_frames is not None:
        assert 17 <= args.build_frames <= required
        paths = paths[:args.build_frames]

    model = load_model(
        str(args.checkpoint_dir / "model_weights.pt"),
        config=str(args.checkpoint_dir / "config.json"),
        compile=False, backbone_bf16=True, attention_backend="triton", mi300x_fast=True,
    )
    install_compile(model)
    rocm_paged_attention.PagedAttention = FrozenAttention
    encoder = SingleFrameEncoder(model)

    lib = ctypes.CDLL(str(args.pacer))
    lib.park.argtypes = [ctypes.c_uint64, ctypes.c_void_p]
    lib.park.restype = ctypes.c_int

    def park(us, stream):
        status = lib.park(us * 100, stream.cuda_stream)
        if status:
            raise RuntimeError(f"Encoder pacing launch failed ({status})")

    install_external_encoder(model, encoder, park)
    producer = torch.cuda.Stream(device=model.device, priority=0)
    consumer = torch.cuda.Stream(device=model.device, priority=-1)
    release_event, ready_event, output_ready = [torch.cuda.Event() for _ in range(3)]
    ready_frame = -1
    pending = None
    validated = {}
    prepare = model.prepare
    original_unpack = stream_module.unpack_cpu_predictions

    def unpack(bundle):
        nonlocal pending, ready_frame
        if pending is not None:
            image, index = pending
            pending = None
            previous_feature = encoder.feature
            with torch.cuda.stream(producer):
                producer.wait_event(release_event)
                park(3000, producer)
                encoder.preprocess(image)
                ready_event.record()
            encoder.feature = previous_feature
            ready_frame = index
        tensor, layout = bundle
        host = torch.empty_like(tensor, device="cpu", pin_memory=True)
        host.copy_(tensor, non_blocking=True)
        output_ready.record()
        output_ready.synchronize()
        return original_unpack((host, layout))

    def decode(path):
        frame = prepare(load_images([path], model.width, model.height).pin_memory())
        validated[id(frame)] = frame, frame._version
        return frame

    def consume_validated(frame):
        found = validated.pop(id(frame), None)
        if found is not None and found[0] is frame and found[1] == frame._version:
            return frame
        return prepare(frame)

    stream_module.unpack_cpu_predictions = unpack
    model.prepare = consume_validated
    timings, committed, snapshots = [], [], {}
    snapshot_indices = {7, 8, 15, 16, 72, 73, 80, 81, 114, 115, 228, 229, len(paths)-1}
    try:
        with ThreadPoolExecutor(1) as decoder, model.create_stream(hip_graph=True) as stream, torch.cuda.stream(consumer):
            futures = {i: decoder.submit(decode, paths[i]) for i in range(2)}
            decoded = {}
            for idx in range(len(paths)):
                if idx < 16:
                    torch.cuda.synchronize()
                started = time.perf_counter()
                for frame in range(idx, min(idx + 2, len(paths))):
                    if frame not in decoded:
                        decoded[frame] = futures.pop(frame).result()
                        later = frame + 2
                        if later < len(paths):
                            futures[later] = decoder.submit(decode, paths[later])
                image = decoded.pop(idx)
                if idx >= model.config.scale_frames:
                    current = torch.cuda.current_stream(model.device)
                    if ready_frame == idx:
                        current.wait_event(ready_event)
                    else:
                        encoder.preprocess(image)
                    encoder.select()
                    if idx >= 16 and idx + 1 < len(paths):
                        release_event.record(current)
                        pending = decoded[idx+1], idx+1
                result = stream.online(image)
                if idx < 16 or idx == len(paths) - 1:
                    torch.cuda.synchronize()
                timings.append((time.perf_counter() - started) * 1000)
                if idx % 32 == 0:
                    print(idx, round(timings[-1], 3), flush=True)
                if result is None:
                    continue
                committed.extend(np.asarray(result["frame_indices"]).tolist())
                for key, value in result.items():
                    array = np.asarray(value)
                    if not np.isfinite(array).all():
                        raise RuntimeError(f"Non-finite {key} at frame {idx}")
                    if idx in snapshot_indices:
                        snapshots[f"{idx}_{key}"] = array.copy()
            assert committed == list(range(len(paths))) and stream.frame_count == len(paths)
    finally:
        stream_module.unpack_cpu_predictions = original_unpack
        model.prepare = prepare

    kernels = _partition.device_caches[torch.cuda.current_device()][0]
    assert kernels, "The application never loaded the frozen paged attention"
    loaded = []
    for kernel in kernels.values():
        info = inspect_code(kernel.asm["amdgcn"], args.code_stage)
        assert kernel.metadata.shared == 16384
        loaded.append({**info, "lds_bytes": kernel.metadata.shared,
                       "asm_sha256": sha256(kernel.asm["amdgcn"].encode()).hexdigest(),
                       "hsaco_sha256": sha256(kernel.asm["hsaco"]).hexdigest()})
    if args.code_manifest:
        expected = json.loads(args.code_manifest.read_text())["priority"]
        if {(v["asm_sha256"], v["hsaco_sha256"]) for v in loaded} != {
            (expected["asm_sha256"], expected["hsaco_sha256"])
        }:
            raise RuntimeError("The live application loaded an unexpected code object")
    record = dict(
        scene=args.scene, geometry=geometry, code_stage=args.code_stage, loaded=loaded,
        committed_frames=len(committed), encoder_lookahead_frames=1, frame_ms=timings,
        torch=str(torch.__version__), hip=torch.version.hip, device=str(torch.cuda.get_device_properties(0)),
    )
    if len(timings) > 80:
        steady = np.asarray(timings[80:])
        record.update(steady_start_frame=80, steady_samples=len(steady),
                      steady_ms=float(steady.mean()), steady_fps=float(1000 / steady.mean()),
                      steady_p95_ms=float(np.percentile(steady, 95)))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output.with_suffix(".npz"), **snapshots)
    args.output.write_text(json.dumps(record, indent=2) + "\n")
    print({key: val for key, val in record.items() if key != "frame_ms"}, flush=True)


if __name__ == "__main__":
    main()
