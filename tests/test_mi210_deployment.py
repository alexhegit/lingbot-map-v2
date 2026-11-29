import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest


def _load_artifact_verifier():
    path = Path(__file__).parents[1] / "deploy/mi210/verify_artifacts.py"
    spec = importlib.util.spec_from_file_location("mi210_verify_artifacts", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_output_publisher():
    path = Path(__file__).parents[1] / "deploy/mi210/publish_output.py"
    spec = importlib.util.spec_from_file_location("mi210_publish_output", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_output_verifier():
    path = Path(__file__).parents[1] / "deploy/mi210/verify_output.py"
    spec = importlib.util.spec_from_file_location("mi210_verify_output", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_deployment_snapshot_excludes_unverified_python_and_is_immutable(tmp_path):
    verifier = _load_artifact_verifier()
    source = tmp_path / "source"
    for directory in ("lingbot_map2", "benchmark", "deploy/mi210"):
        (source / directory).mkdir(parents=True, exist_ok=True)
    for relative in (
        "lingbot_map2/model.py",
        "benchmark/run.py",
        "infer.py",
        "demo.py",
        "download_model.py",
        "pyproject.toml",
        "deploy/mi210/entrypoint.sh",
        "deploy/mi210/launch.sh",
        "deploy/mi210/verify_artifacts.py",
    ):
        path = source / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(relative)
    (source / "sitecustomize.py").write_text("raise RuntimeError('unverified')")
    inductor = tmp_path / "inductor"
    triton = tmp_path / "triton"
    inductor.mkdir()
    triton.mkdir()
    (inductor / "kernel.bin").write_bytes(b"inductor")
    (triton / "kernel.bin").write_bytes(b"triton")

    snapshot = tmp_path / "snapshot"
    verifier.snapshot_artifacts(source, inductor, triton, snapshot)

    assert not (snapshot / "source/sitecustomize.py").exists()
    assert (snapshot / "source/lingbot_map2/model.py").read_text() == (
        "lingbot_map2/model.py"
    )
    (source / "lingbot_map2/model.py").write_text("mutated")
    (inductor / "kernel.bin").write_bytes(b"mutated")
    assert (snapshot / "source/lingbot_map2/model.py").read_text() != "mutated"
    assert (snapshot / "inductor/kernel.bin").read_bytes() == b"inductor"


def test_deployment_launcher_mounts_only_snapshots_and_dedicated_output_staging():
    launcher = (Path(__file__).parents[1] / "deploy/mi210/launch.sh").read_text()

    assert '"$SCRATCH/source:/workspace:ro"' in launcher
    assert '"$SCRATCH/inductor:/eval/cache-maxauto:ro"' in launcher
    assert '"$SCRATCH/triton:/eval/triton-maxauto:ro"' in launcher
    assert '"$OUTPUT_STAGING:/output"' in launcher
    assert "--entrypoint /bin/sh" in launcher
    assert '--user "$RUN_UID:$(id -g)"' in launcher
    assert '"$RUN_UID" -ne 0' in launcher
    assert "--read-only" in launcher
    assert '--device="$RENDER_NODE"' in launcher
    assert "--device=/dev/dri" not in launcher
    assert "ROCR_VISIBLE_DEVICES" not in launcher
    assert "HIP_VISIBLE_DEVICES" not in launcher
    assert "publish_output.py" in launcher
    assert '"$SCRATCH/source/deploy/mi210/publish_output.py"' in launcher
    assert '"$SCRATCH/runtime-manifest.json"' in launcher
    assert "--validated-manifest-out" in launcher
    assert '"$SCRIPT_DIR" = "$SOURCE_DEPLOY"' in launcher
    assert "IMAGE=$(manifest_value image.reference)" in launcher
    assert 'mv "$OUTPUT_STAGING/$OUTPUT_NAME" "$OUTPUT"' not in launcher
    assert (
        '"$SCRATCH/source/deploy/mi210/entrypoint.sh:/mi210-entrypoint.sh:ro"'
        in launcher
    )
    assert '"$SOURCE_ROOT:/workspace:ro"' not in launcher
    assert '"$OUTPUT_PARENT:/output"' not in launcher


def test_output_publication_is_atomic_and_never_replaces_existing_target(tmp_path):
    publisher = _load_output_publisher()
    publisher._load_verifier = lambda: (lambda _output, _manifest: None)
    staging = tmp_path / ".staging"
    source = staging / "run"
    source.mkdir(parents=True)
    (source / "manifest.json").write_text("source")
    target = tmp_path / "run"
    target.mkdir()
    (target / "owner").write_text("existing")

    with pytest.raises(FileExistsError):
        publisher.publish(source, target, tmp_path / "runtime.json")
    assert source.is_dir()
    assert (target / "owner").read_text() == "existing"

    (target / "owner").unlink()
    target.rmdir()
    publisher.publish(source, target, tmp_path / "runtime.json")
    assert not source.exists()
    assert (target / "manifest.json").read_text() == "source"


def test_output_publication_rejects_symlink_source(tmp_path):
    publisher = _load_output_publisher()
    external = tmp_path / "external"
    external.mkdir()
    staging = tmp_path / ".staging"
    staging.mkdir()
    source = staging / "run"
    source.symlink_to(external, target_is_directory=True)

    with pytest.raises(ValueError, match="real directory"):
        publisher.publish(source, tmp_path / "run", tmp_path / "runtime.json")
    assert source.is_symlink()
    assert not (tmp_path / "run").exists()


def test_runtime_manifest_schema_and_digest_binding_are_enforced():
    verifier = _load_artifact_verifier()
    root = Path(__file__).parents[1] / "deploy/mi210"
    manifest = json.loads((root / "runtime-manifest.json").read_text())
    verifier.validate_manifest(manifest)

    bad = json.loads(json.dumps(manifest))
    bad["unexpected"] = True
    with pytest.raises(SystemExit, match="unsupported fields"):
        verifier.validate_manifest(bad)
    bad = json.loads(json.dumps(manifest))
    bad["image"]["digest"] = "sha256:" + "0" * 64
    with pytest.raises(SystemExit, match="reference and digest disagree"):
        verifier.validate_manifest(bad)


def test_output_verifier_requires_complete_regular_declared_artifacts(tmp_path):
    verifier = _load_output_verifier()
    runtime = Path(__file__).parents[1] / "deploy/mi210/runtime-manifest.json"
    output = tmp_path / "run"
    output.mkdir()
    (output / "000000_000001.npz").write_bytes(b"not a numpy file")
    receipt = {
        "release": "test",
        "checkpoint_sha256": "0" * 64,
        "checkpoint_config": {"scale_frames": 8},
        "checkpoint_config_path": "/model/config.json",
        "temporal_capacity": 1024,
        "depth_enabled": True,
        "attention": "test",
        "precision": "test",
        "compile": "test",
        "status": "complete",
        "attention_backend_requested": "vllm",
        "attention_backend_resolved": "vllm",
        "versions": {
            "torch": "2.13.0+rocm10.0.0",
            "numpy": "2.2.6",
            "vllm": "0.34.0+rocm100",
        },
        "input_count": 1,
        "image_paths": ["/input/000000.png"],
        "persistent_raw_ids": [0],
        "keyframe_policy": "test",
        "keyframe_interval": 1,
        "input_wh": [2, 2],
        "pose_convention": "C2W",
        "scene_scale": "arbitrary",
        "completed_outputs": ["000000_000001.npz"],
    }
    (output / "manifest.json").write_text(json.dumps(receipt))
    with pytest.raises(SystemExit, match="invalid NPZ"):
        verifier.main(["--output", str(output), "--runtime-manifest", str(runtime)])

    np.savez(
        output / "000000_000001.npz",
        poses_c2w=np.zeros((1, 4, 4), dtype=np.float32),
        intrinsics=np.zeros((1, 3, 3), dtype=np.float32),
        pose_enc=np.zeros((1, 9), dtype=np.float32),
        depth=np.zeros((1, 2, 2, 1), dtype=np.float32),
        depth_conf=np.zeros((1, 2, 2), dtype=np.float32),
        frame_indices=np.array([0], dtype=np.int64),
        raw_indices=np.array([0], dtype=np.int64),
    )
    verifier.main(["--output", str(output), "--runtime-manifest", str(runtime)])

    receipt["status"] = "partial"
    (output / "manifest.json").write_text(json.dumps(receipt))
    with pytest.raises(SystemExit, match="not complete"):
        verifier.main(["--output", str(output), "--runtime-manifest", str(runtime)])


def test_output_verifier_accepts_exact_compiled_long_input_warmup(tmp_path):
    verifier = _load_output_verifier()
    runtime = Path(__file__).parents[1] / "deploy/mi210/runtime-manifest.json"
    output = tmp_path / "run"
    output.mkdir()
    np.savez(
        output / "000000_000002.npz",
        poses_c2w=np.zeros((2, 4, 4), dtype=np.float32),
        intrinsics=np.zeros((2, 3, 3), dtype=np.float32),
        pose_enc=np.zeros((2, 9), dtype=np.float32),
        depth=np.zeros((2, 2, 2, 1), dtype=np.float32),
        depth_conf=np.zeros((2, 2, 2), dtype=np.float32),
        frame_indices=np.array([0, 1], dtype=np.int64),
        raw_indices=np.array([0, 1], dtype=np.int64),
    )
    receipt = {
        "release": "test",
        "checkpoint_sha256": "0" * 64,
        "checkpoint_config": {"scale_frames": 1},
        "checkpoint_config_path": "/model/config.json",
        "temporal_capacity": 1024,
        "depth_enabled": True,
        "attention": "test",
        "precision": "test",
        "compile": "test",
        "status": "complete",
        "attention_backend_requested": "vllm",
        "attention_backend_resolved": "vllm",
        "versions": {
            "torch": "2.13.0+rocm10.0.0",
            "numpy": "2.2.6",
            "vllm": "0.34.0+rocm100",
        },
        "input_count": 2,
        "image_paths": ["/input/000000.png", "/input/000001.png"],
        "persistent_raw_ids": [0, 1],
        "keyframe_policy": "test",
        "keyframe_interval": 1,
        "input_wh": [2, 2],
        "pose_convention": "C2W",
        "scene_scale": "arbitrary",
        "completed_outputs": ["000000_000002.npz"],
        "warmup": {"frames": 2, "passes": 3, "input_wh": [2, 2]},
    }
    (output / "manifest.json").write_text(json.dumps(receipt))
    verifier.main(["--output", str(output), "--runtime-manifest", str(runtime)])

    receipt["warmup"]["passes"] = 1
    (output / "manifest.json").write_text(json.dumps(receipt))
    with pytest.raises(SystemExit, match="warmup metadata"):
        verifier.main(["--output", str(output), "--runtime-manifest", str(runtime)])


def test_output_verifier_rejects_symlink_output(tmp_path):
    verifier = _load_output_verifier()
    runtime = Path(__file__).parents[1] / "deploy/mi210/runtime-manifest.json"
    external = tmp_path / "external"
    external.mkdir()
    output = tmp_path / "run"
    output.symlink_to(external, target_is_directory=True)
    with pytest.raises(SystemExit, match="real directory"):
        verifier.main(["--output", str(output), "--runtime-manifest", str(runtime)])
