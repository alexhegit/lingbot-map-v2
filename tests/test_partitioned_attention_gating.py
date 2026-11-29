import sys
import types
from types import SimpleNamespace

import pytest
import torch


def _import_partition_module_without_vllm(monkeypatch):
    fake_tl = SimpleNamespace(constexpr=lambda value: value)
    fake_triton = SimpleNamespace(jit=lambda function: function)
    package = types.ModuleType("vllm")
    triton_utils = types.ModuleType("vllm.triton_utils")
    triton_utils.tl = fake_tl
    triton_utils.triton = fake_triton
    monkeypatch.setitem(sys.modules, "vllm", package)
    monkeypatch.setitem(sys.modules, "vllm.triton_utils", triton_utils)
    sys.modules.pop("lingbot_map2.layers.rocm_partitioned_attention", None)
    from lingbot_map2.layers import rocm_partitioned_attention

    return rocm_partitioned_attention


@pytest.mark.parametrize(
    ("arch", "expected"),
    [
        ("gfx90a", True),
        ("gfx90a:sramecc+:xnack-", True),
        ("gfx942", False),
        ("", False),
    ],
)
def test_partition_specialization_architecture_gate(monkeypatch, arch, expected):
    module = _import_partition_module_without_vllm(monkeypatch)
    properties = SimpleNamespace(gcnArchName=arch)
    assert module._is_gfx90a("cuda:0", lambda _device: properties) is expected


def test_partition_eligibility_falls_back_before_shape_checks_off_gfx90a(monkeypatch):
    module = _import_partition_module_without_vllm(monkeypatch)
    monkeypatch.setattr(torch.version, "hip", "7.15")
    monkeypatch.setattr(module, "_is_gfx90a", lambda _device: False)
    workspace = SimpleNamespace(device=torch.device("cuda:0"))
    assert not module.is_eligible(
        object(), object(), object(), None, None, None, workspace
    )


def test_specialization_configuration_requires_exact_qualified_shape(monkeypatch):
    module = _import_partition_module_without_vllm(monkeypatch)
    monkeypatch.setattr(module, "_is_gfx90a", lambda _device: True)
    qualified = {
        "heads": 16,
        "dim": 64,
        "patches": 576,
        "special": 5,
        "scale": 8,
        "window": 64,
        "capacity": 1024,
        "device": torch.device("cuda:0"),
    }
    assert module.supports_cache_configuration(**qualified)
    for key, value in (
        ("heads", 8),
        ("patches", 512),
        ("capacity", 1_000_000),
    ):
        candidate = dict(qualified)
        candidate[key] = value
        assert not module.supports_cache_configuration(**candidate)
