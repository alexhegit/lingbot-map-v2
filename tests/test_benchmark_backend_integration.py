import sys

import pytest


def test_low_level_benchmark_cli_forwards_attention_backend(monkeypatch, tmp_path):
    from benchmark import run

    plan = {
        "protocol": {"kind": "pose", "name": "test", "input_wh": [1, 1]},
        "scenes": [{"name": "scene"}],
        "plan_id": "plan",
    }
    seen = {}
    monkeypatch.setattr(run, "load_plan", lambda _path: plan)
    monkeypatch.setattr(run, "source_identity", lambda: "source")
    monkeypatch.setattr(run, "run_scene", lambda *_args: None)

    def fake_load_model(*args, **kwargs):
        seen.update(kwargs)
        return object()

    monkeypatch.setattr(run, "load_model", fake_load_model)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "benchmark/run.py",
            "--plan",
            "plan.json",
            "--checkpoint",
            "model.pt",
            "--output",
            str(tmp_path / "predictions"),
            "--attention-backend",
            "aiter",
            "--no-compile",
        ],
    )
    run.main()
    assert seen["attention_backend"] == "aiter"


@pytest.mark.parametrize(
    ("attention_backend", "valid"),
    [("vllm", True), (["vllm"], False), ({"name": "vllm"}, False)],
)
def test_method_config_validates_attention_backend(tmp_path, attention_backend, valid):
    yaml = pytest.importorskip("yaml")
    from benchmark.benchmark.core.config import read_configs

    (tmp_path / "methods").mkdir()
    (tmp_path / "datasets").mkdir()
    (tmp_path / "base.yaml").write_text(
        yaml.safe_dump(
            {
                "workspace": "work",
                "datasets": ["kitti"],
                "methods": ["lingbot_map2"],
            }
        )
    )
    (tmp_path / "methods/lingbot_map2.yaml").write_text(
        yaml.safe_dump(
            {
                "model": "GCRStream",
                "_mode": "online",
                "_checkpoint": None,
                "_config": None,
                "_attention_backend": attention_backend,
            }
        )
    )
    (tmp_path / "datasets/kitti.yaml").write_text(
        yaml.safe_dump(
            {
                "protocol": "kitti_trajectory",
                "raw_data_root": "raw",
                "reference_root": None,
            }
        )
    )
    if valid:
        config = read_configs(tmp_path / "base.yaml")[0]
        assert config["attention_backend"] == "vllm"
    else:
        with pytest.raises(ValueError, match="_attention_backend"):
            read_configs(tmp_path / "base.yaml")


def test_runtime_identity_rejects_requested_or_resolved_backend_mismatch():
    from benchmark.benchmark.core.config import verify_runtime_identity

    expected = {
        "attention_backend_requested": "vllm",
        "attention_backend_resolved": "vllm",
        "versions": {"torch": "2", "numpy": "2", "vllm": "1"},
    }
    verify_runtime_identity(dict(expected), expected)
    for key, value in (
        ("attention_backend_requested", "auto"),
        ("attention_backend_resolved", "aiter"),
        ("versions", {"torch": "2", "numpy": "2", "vllm": "other"}),
    ):
        actual = dict(expected)
        actual[key] = value
        with pytest.raises(ValueError, match="backend/runtime"):
            verify_runtime_identity(actual, expected)
