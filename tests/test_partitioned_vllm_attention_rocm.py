import importlib.util
import math

import pytest
import torch


def _has_qualified_gfx90a():
    if not torch.cuda.is_available() or torch.version.hip is None:
        return False
    properties = torch.cuda.get_device_properties(torch.cuda.current_device())
    architecture = getattr(
        properties, "gcnArchName", getattr(properties, "gcn_arch_name", "")
    )
    return isinstance(architecture, str) and architecture.split(":", 1)[0] == "gfx90a"


requires_rocm_vllm = pytest.mark.skipif(
    not _has_qualified_gfx90a() or importlib.util.find_spec("vllm") is None,
    reason="requires a physical gfx90a ROCm GPU and vLLM",
)


def _module():
    from lingbot_map2.layers import rocm_partitioned_attention

    return rocm_partitioned_attention


def _caches(context, *, extra_pages=3, seed=0):
    from vllm.v1.attention.ops.paged_attn import PagedAttention

    pages = math.ceil(max(context, 1) / 576)
    physical = pages + extra_pages
    raw = torch.empty((2, physical, 576 * 16 * 64), device="cuda", dtype=torch.bfloat16)
    key_cache, value_cache = PagedAttention.split_kv_cache(raw, 16, 64)
    generator = torch.Generator(device="cuda").manual_seed(seed)
    logical_k = torch.randn(
        (max(context, 1), 16, 64),
        generator=generator,
        device="cuda",
        dtype=torch.bfloat16,
    )
    logical_v = torch.randn_like(logical_k)
    table = torch.randperm(physical, generator=generator, device="cuda")[:pages].to(
        torch.int32
    )
    if context:
        slots = (
            table[:, None].to(torch.long) * 576 + torch.arange(576, device="cuda")[None]
        ).flatten()[:context]
        PagedAttention.write_to_paged_cache(
            logical_k[:context],
            logical_v[:context],
            key_cache,
            value_cache,
            slots,
            "auto",
            torch.ones((), device="cuda"),
            torch.ones((), device="cuda"),
            False,
        )
    return key_cache, value_cache, table, logical_k[:context], logical_v[:context]


def _inputs(seed=13):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    q = torch.randn(
        (581, 16, 64), generator=generator, device="cuda", dtype=torch.bfloat16
    )
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    return q, k, v


def _reference(q, prefix_k, prefix_v, k, v):
    keys = torch.cat((prefix_k, k))
    values = torch.cat((prefix_v, v))
    return torch.nn.functional.scaled_dot_product_attention(
        q.transpose(0, 1)[None],
        keys.transpose(0, 1)[None],
        values.transpose(0, 1)[None],
        is_causal=False,
    )[0].transpose(0, 1)


class _LaunchRecorder:
    def __init__(self):
        self.calls = []

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            self.calls.append((grid, kwargs))

        return launch


@requires_rocm_vllm
@pytest.mark.parametrize(
    ("context", "expected_parts", "expected_page_aligned"),
    [(41472, 9, False)],
)
def test_partitioned_launches_active_parts_and_boundary_regime(
    monkeypatch, context, expected_parts, expected_page_aligned
):
    module = _module()
    context_launch = _LaunchRecorder()
    reduce_launch = _LaunchRecorder()
    monkeypatch.setattr(module, "_partition_context_kernel", context_launch)
    monkeypatch.setattr(module, "_partition_reduce_kernel", reduce_launch)
    monkeypatch.setattr(module, "is_eligible", lambda *_args: True)

    workspace = module.PartitionedAttentionWorkspace(46011, torch.device("cuda"))
    q, k, v = _inputs()
    kc, vc, table, _, _ = _caches(context, seed=context)
    module.partitioned_attention(
        q,
        k,
        v,
        kc,
        vc,
        table,
        context,
        workspace,
        validate_metadata=False,
    )

    assert context_launch.calls[0][0] == (
        module.HEADS,
        module.NUM_Q_TILES * expected_parts,
    )
    assert context_launch.calls[0][1]["NUM_PARTS"] == expected_parts
    assert context_launch.calls[0][1]["PAGE_ALIGNED"] is expected_page_aligned
    assert reduce_launch.calls[0][1]["NUM_PARTS"] == expected_parts


@requires_rocm_vllm
@pytest.mark.parametrize(
    ("context", "tail_tiles"),
    [(41477, 1), (42321, 14), (46011, 71)],
)
def test_hybrid_long_context_launches_nine_full_parts_exact_tail_and_reducer(
    monkeypatch, context, tail_tiles
):
    module = _module()
    full_launch = _LaunchRecorder()
    tail_launch = _LaunchRecorder()
    reduce_launch = _LaunchRecorder()
    monkeypatch.setattr(module, "_hybrid_full_context_kernel", full_launch)
    monkeypatch.setattr(module, "_hybrid_tail_current_kernel", tail_launch)
    monkeypatch.setattr(module, "_hybrid_reduce_kernel", reduce_launch)
    monkeypatch.setattr(module, "is_eligible", lambda *_args: True)

    workspace = module.PartitionedAttentionWorkspace(46011, torch.device("cuda"))
    q, k, v = _inputs(context)
    kc, vc, table, _, _ = _caches(context, seed=context)
    module.partitioned_attention(
        q, k, v, kc, vc, table, context, workspace, validate_metadata=False
    )

    assert full_launch.calls == [
        (
            (module.HEADS, module.NUM_Q_TILES * 9),
            pytest.approx(
                {
                    "num_warps": 4,
                    "num_stages": 2,
                    "kpack": 2,
                    "waves_per_eu": 2,
                }
            ),
        )
    ]
    assert tail_launch.calls[0][0] == (module.HEADS, module.NUM_Q_TILES)
    assert tail_launch.calls[0][1]["TAIL_TILES"] == tail_tiles
    assert tail_launch.calls[0][1]["num_stages"] == 2
    assert reduce_launch.calls[0][0] == (module.HEADS, module.NUM_Q_TILES)
    assert reduce_launch.calls[0][1]["NUM_PARTS"] == 10


@requires_rocm_vllm
@pytest.mark.parametrize("context", [41476, 41477, 42321, 46011])
def test_hybrid_long_context_matches_sdpa_is_finite_and_includes_current_once(context):
    module = _module()
    workspace = module.PartitionedAttentionWorkspace(46011, torch.device("cuda"))
    q, k, v = _inputs(context)
    kc, vc, table, pk, pv = _caches(context, seed=context)

    out = module.partitioned_attention(q, k, v, kc, vc, table, context, workspace)
    once = _reference(q, pk, pv, k, v)
    twice = _reference(q, pk, pv, torch.cat((k, k)), torch.cat((v, v)))

    assert torch.isfinite(out).all()
    torch.testing.assert_close(out, once, atol=2e-3, rtol=1e-2)
    assert not torch.allclose(out, twice, atol=1e-3, rtol=1e-3)


@requires_rocm_vllm
def test_partitioned_large_finite_values_do_not_overflow_partial_accumulators():
    module = _module()
    context = module.CTX_PARTITION
    workspace = module.PartitionedAttentionWorkspace(46011, torch.device("cuda"))
    q = torch.zeros((581, 16, 64), device="cuda", dtype=torch.bfloat16)
    k = torch.zeros_like(q)
    v = torch.full_like(q, 20.0)
    kc, vc, table, _, _ = _caches(context, seed=99)
    vc.fill_(20.0)

    out = module.partitioned_attention(q, k, v, kc, vc, table, context, workspace)

    assert torch.isfinite(out).all()
    torch.testing.assert_close(out, torch.full_like(out, 20.0), atol=0.02, rtol=0)


@requires_rocm_vllm
@pytest.mark.parametrize("context", [0, 1, 63, 64, 575, 576, 577, 4095, 4096, 4097])
def test_partitioned_q581_randomized_logical_pages_matches_sdpa(context):
    module = _module()
    workspace = module.PartitionedAttentionWorkspace(46011, torch.device("cuda"))
    q, k, v = _inputs(context + 7)
    kc, vc, table, pk, pv = _caches(context, seed=context + 1)
    out = module.partitioned_attention(q, k, v, kc, vc, table, context, workspace)
    expected = _reference(q, pk, pv, k, v)
    assert out.shape == q.shape
    assert out.dtype == torch.bfloat16
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out, expected, atol=2e-3, rtol=1e-2)


@requires_rocm_vllm
@pytest.mark.parametrize("context", [575, 577, 4095, 4097])
def test_partitioned_partial_physical_page_does_not_overread(context):
    module = _module()
    workspace = module.PartitionedAttentionWorkspace(46011, torch.device("cuda"))
    q, k, v = _inputs(context)
    kc, vc, table, pk, pv = _caches(context, seed=context)
    out = module.partitioned_attention(q, k, v, kc, vc, table, context, workspace)
    torch.testing.assert_close(out, _reference(q, pk, pv, k, v), atol=2e-3, rtol=1e-2)
    assert torch.isfinite(out).all()


@requires_rocm_vllm
def test_partitioned_q581_includes_dense_current_kv_exactly_once():
    module = _module()
    workspace = module.PartitionedAttentionWorkspace(46011, torch.device("cuda"))
    q, k, v = _inputs(123)
    kc, vc, table, pk, pv = _caches(64, seed=5)
    out = module.partitioned_attention(q, k, v, kc, vc, table, 64, workspace)
    once = _reference(q, pk, pv, k, v)
    twice = _reference(q, pk, pv, torch.cat((k, k)), torch.cat((v, v)))
    torch.testing.assert_close(out, once, atol=2e-3, rtol=1e-2)
    assert not torch.allclose(out, twice, atol=1e-3, rtol=1e-3)


@requires_rocm_vllm
def test_scalar_partitioned_random_pages_includes_dense_current_kv_exactly_once():
    module = _module()
    context = module.SCALAR_LOOKUP_MIN_CONTEXT
    workspace = module.PartitionedAttentionWorkspace(46011, torch.device("cuda"))
    q, k, v = _inputs(41477)
    kc, vc, table, pk, pv = _caches(context, seed=20261128)

    out = module.partitioned_attention(q, k, v, kc, vc, table, context, workspace)
    once = _reference(q, pk, pv, k, v)
    twice = _reference(q, pk, pv, torch.cat((k, k)), torch.cat((v, v)))

    assert torch.isfinite(out).all()
    torch.testing.assert_close(out, once, atol=2e-3, rtol=1e-2)
    assert not torch.allclose(out, twice, atol=1e-3, rtol=1e-3)


@requires_rocm_vllm
def test_partitioned_workspace_reused_and_supports_configured_maximum():
    module = _module()
    workspace = module.PartitionedAttentionWorkspace(46011, torch.device("cuda"))
    pointers = workspace.data_ptrs
    q, k, v = _inputs(91)
    for context in (41472, 46011):
        kc, vc, table, pk, pv = _caches(context, seed=context)
        out = module.partitioned_attention(q, k, v, kc, vc, table, context, workspace)
        assert workspace.data_ptrs == pointers
        assert torch.isfinite(out).all()
        torch.testing.assert_close(
            out, _reference(q, pk, pv, k, v), atol=2e-3, rtol=1e-2
        )


@requires_rocm_vllm
def test_partitioned_rejects_context_above_preallocated_bound_before_launch():
    module = _module()
    workspace = module.PartitionedAttentionWorkspace(46011, torch.device("cuda"))
    q, k, v = _inputs()
    kc, vc, table, _, _ = _caches(1)
    with pytest.raises(ValueError, match="workspace maximum"):
        module.partitioned_attention(q, k, v, kc, vc, table, 46012, workspace)


@requires_rocm_vllm
def test_partitioned_rejects_invalid_page_metadata_before_launch():
    module = _module()
    workspace = module.PartitionedAttentionWorkspace(46011, torch.device("cuda"))
    q, k, v = _inputs()
    kc, vc, table, _, _ = _caches(577)
    with pytest.raises(ValueError, match="block table"):
        module.partitioned_attention(q, k, v, kc, vc, table[:1], 577, workspace)
    bad = table.clone()
    bad[0] = kc.shape[0]
    with pytest.raises(ValueError, match="physical page"):
        module.partitioned_attention(q, k, v, kc, vc, bad, 577, workspace)


@requires_rocm_vllm
def test_partitioned_unsupported_shape_is_ineligible():
    module = _module()
    workspace = module.PartitionedAttentionWorkspace(46011, torch.device("cuda"))
    q, k, v = _inputs()
    kc, vc, table, _, _ = _caches(577)
    assert module.is_eligible(q, k, v, kc, vc, table, workspace)
    assert not module.is_eligible(q[:-1], k, v, kc, vc, table, workspace)
    assert not module.is_eligible(q.float(), k, v, kc, vc, table, workspace)
    assert not module.is_eligible(q, k, v, kc, vc[:-1], table, workspace)
    storage = torch.empty(table.numel() * 2, device="cuda", dtype=torch.int32)
    storage[::2] = table
    strided_table = storage[::2]
    assert not strided_table.is_contiguous()
    assert not module.is_eligible(q, k, v, kc, vc, strided_table, workspace)
