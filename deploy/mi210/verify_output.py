#!/usr/bin/env python3
"""Validate a completed inference receipt and every published artifact."""

import argparse
import json
import re
import stat
import zipfile
from pathlib import Path
from typing import NoReturn

import numpy as np

_REQUIRED_ARRAYS = {
    "poses_c2w",
    "intrinsics",
    "pose_enc",
    "depth",
    "depth_conf",
    "frame_indices",
    "raw_indices",
}
_OUTPUT_NAME = re.compile(r"^(\d{6})_(\d{6})\.npz$")
_RECEIPT_FIELDS = {
    "release",
    "checkpoint_sha256",
    "checkpoint_config",
    "checkpoint_config_path",
    "temporal_capacity",
    "depth_enabled",
    "attention",
    "precision",
    "compile",
    "attention_backend_requested",
    "attention_backend_resolved",
    "versions",
    "status",
    "input_count",
    "image_paths",
    "persistent_raw_ids",
    "keyframe_policy",
    "keyframe_interval",
    "input_wh",
    "pose_convention",
    "scene_scale",
    "completed_outputs",
}


def fail(message) -> NoReturn:
    raise SystemExit(f"FAIL: {message}")


def regular_file(path):
    try:
        mode = path.lstat().st_mode
    except OSError as error:
        fail(f"cannot inspect {path}: {error}")
    return stat.S_ISREG(mode)


def verify(output: Path, runtime_manifest: Path):
    output = Path(output)
    runtime_manifest = Path(runtime_manifest)
    try:
        output_mode = output.lstat().st_mode
    except OSError as error:
        fail(f"cannot inspect output: {error}")
    if not stat.S_ISDIR(output_mode) or output.is_symlink():
        fail("output must be a real directory")
    for path in output.rglob("*"):
        if path.is_symlink():
            fail(f"output contains a symlink: {path}")
        mode = path.lstat().st_mode
        if not (stat.S_ISDIR(mode) or stat.S_ISREG(mode)):
            fail(f"output contains a non-regular entry: {path}")

    receipt_path = output / "manifest.json"
    if not regular_file(receipt_path):
        fail("manifest.json must be a regular file")
    try:
        receipt = json.loads(receipt_path.read_text())
        runtime = json.loads(runtime_manifest.read_text())
    except (OSError, json.JSONDecodeError) as error:
        fail(f"invalid receipt or runtime manifest: {error}")
    fields = set(receipt) if isinstance(receipt, dict) else set()
    if fields not in (_RECEIPT_FIELDS, _RECEIPT_FIELDS | {"warmup"}):
        fail("receipt fields do not match the deployment contract")

    expected_versions = {
        "torch": runtime["runtime"]["torch"],
        "numpy": runtime["runtime"]["numpy"],
        "vllm": runtime["runtime"]["vllm"],
    }
    versions = receipt.get("versions")
    if versions != expected_versions:
        fail("receipt runtime versions do not match the qualified runtime")
    expected_backend = runtime["attention_backend"]
    if receipt.get("attention_backend_requested") != expected_backend:
        fail("output manifest did not request the qualified backend")
    if receipt.get("attention_backend_resolved") != expected_backend:
        fail("output manifest did not resolve the qualified backend")
    if receipt.get("status") != "complete":
        fail("output receipt is not complete")

    count = receipt.get("input_count")
    image_paths = receipt.get("image_paths")
    input_wh = receipt.get("input_wh")
    if type(count) is not int or count <= 0:
        fail("receipt input_count must be a positive integer")
    if not isinstance(image_paths, list) or len(image_paths) != count:
        fail("receipt image coverage does not match input_count")
    if (
        not isinstance(input_wh, list)
        or len(input_wh) != 2
        or any(type(item) is not int or item <= 0 for item in input_wh)
    ):
        fail("receipt input_wh must contain positive integer width and height")
    width, height = input_wh
    config = receipt.get("checkpoint_config")
    scale_frames = config.get("scale_frames") if isinstance(config, dict) else None
    if type(scale_frames) is not int or scale_frames <= 0:
        fail("receipt checkpoint_config.scale_frames must be a positive integer")
    warmup = receipt.get("warmup")
    if count > scale_frames:
        if not isinstance(warmup, dict) or set(warmup) != {
            "frames",
            "passes",
            "input_wh",
        }:
            fail("compiled long-input receipt must contain exact warmup metadata")
        if (
            type(warmup["frames"]) is not int
            or not scale_frames < warmup["frames"] <= scale_frames + 2
            or warmup["passes"] != 3
            or warmup["input_wh"] != input_wh
        ):
            fail("receipt warmup metadata does not match the compiled runtime")
    elif warmup is not None:
        fail("short-input receipt must not contain warmup metadata")

    completed = receipt.get("completed_outputs")
    if (
        not isinstance(completed, list)
        or not completed
        or completed != sorted(completed)
        or len(set(completed)) != len(completed)
    ):
        fail("receipt completed_outputs must be a sorted non-empty unique list")
    for name in completed:
        if not isinstance(name, str) or _OUTPUT_NAME.fullmatch(name) is None:
            fail("receipt contains an unsafe output name")
    actual_npz = {path.name for path in output.glob("*.npz") if regular_file(path)}
    if actual_npz != set(completed):
        fail("receipt output list does not match regular NPZ artifacts")

    covered = []
    for name in completed:
        path = output / name
        match = _OUTPUT_NAME.fullmatch(name)
        assert match is not None
        try:
            with np.load(path, allow_pickle=False) as archive:
                if set(archive.files) != _REQUIRED_ARRAYS:
                    fail(f"NPZ keys do not match the deployment contract: {name}")
                arrays = {key: archive[key] for key in archive.files}
        except (OSError, ValueError, EOFError, zipfile.BadZipFile) as error:
            fail(f"invalid NPZ artifact {name}: {error}")
        raw = arrays["raw_indices"]
        frames = arrays["frame_indices"]
        size = raw.shape[0] if raw.ndim == 1 else -1
        expected_shapes = {
            "poses_c2w": (size, 4, 4),
            "intrinsics": (size, 3, 3),
            "pose_enc": (size, 9),
            "depth": (size, height, width, 1),
            "depth_conf": (size, height, width),
            "frame_indices": (size,),
            "raw_indices": (size,),
        }
        if size <= 0 or any(
            arrays[key].shape != shape for key, shape in expected_shapes.items()
        ):
            fail(f"NPZ shapes do not match the deployment contract: {name}")
        if raw.dtype != np.int64 or frames.dtype != np.int64:
            fail(f"NPZ index dtypes do not match the deployment contract: {name}")
        if any(
            arrays[key].dtype != np.float32
            for key in _REQUIRED_ARRAYS - {"raw_indices", "frame_indices"}
        ):
            fail(f"NPZ floating dtypes do not match the deployment contract: {name}")
        if any(not np.isfinite(array).all() for array in arrays.values()):
            fail(f"NPZ contains NaN or Inf: {name}")
        start, stop = map(int, match.groups())
        if raw.tolist() != list(range(start, stop)) or stop - start != size:
            fail(f"NPZ raw_indices do not match its filename: {name}")
        covered.extend(raw.tolist())
    if covered != list(range(count)):
        fail("NPZ raw_indices do not provide contiguous input coverage")

    allowed = {"manifest.json", "progress.json", *completed}
    if {path.name for path in output.iterdir()} - allowed:
        fail("output contains undeclared top-level artifacts")
    print(
        f"OK: complete receipt with {count} inputs and "
        f"{len(completed)} NPZ artifacts"
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--runtime-manifest", type=Path, required=True)
    args = parser.parse_args(argv)
    verify(args.output, args.runtime_manifest)


if __name__ == "__main__":
    main()
