import importlib.util
from types import SimpleNamespace

import pytest
import torch

from lingbot_map2.aggregator.stream import Stream
from lingbot_map2.layers.flashinfer_cache import PagedKVCache

requires_rocm = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is None,
    reason="requires a ROCm GPU",
)
requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.cuda is None,
    reason="requires a CUDA GPU",
)
requires_kernels = pytest.mark.skipif(
    importlib.util.find_spec("kernels") is None,
    reason="requires the Hugging Face kernels package",
)
requires_vllm = pytest.mark.skipif(
    importlib.util.find_spec("vllm") is None,
    reason="requires vLLM",
)
requires_flashinfer = pytest.mark.skipif(
    importlib.util.find_spec("flashinfer") is None,
    reason="requires FlashInfer",
)


def _has_qualified_gfx90a():
    if not torch.cuda.is_available() or torch.version.hip is None:
        return False
    properties = torch.cuda.get_device_properties(torch.cuda.current_device())
    architecture = getattr(
        properties, "gcnArchName", getattr(properties, "gcn_arch_name", "")
    )
    return isinstance(architecture, str) and architecture.split(":", 1)[0] == "gfx90a"


requires_gfx90a = pytest.mark.skipif(
    not _has_qualified_gfx90a(), reason="requires a physical gfx90a ROCm GPU"
)


def _frame(seed, tokens, heads, dim):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    key = torch.randn(
        tokens, heads, dim, generator=generator, device="cuda", dtype=torch.bfloat16
    )
    value = torch.randn_like(key)
    query = torch.randn_like(key)
    return key, value, query


def _reference(query, frames, special):
    keys = torch.cat(
        [*(key[special:] for key, _ in frames), *(key[:special] for key, _ in frames)]
    )
    values = torch.cat(
        [
            *(value[special:] for _, value in frames),
            *(value[:special] for _, value in frames),
        ]
    )
    return torch.nn.functional.scaled_dot_product_attention(
        query.transpose(0, 1)[None],
        keys.transpose(0, 1)[None],
        values.transpose(0, 1)[None],
        is_causal=False,
    )[0].transpose(0, 1)


def _validation_cache():
    cache = PagedKVCache.__new__(PagedKVCache)
    cache.layers = 2
    cache.heads = 3
    cache.dim = 4
    cache.patches = 7
    cache.special = 2
    cache.dtype = torch.bfloat16
    cache.device = torch.device("cpu")
    cache.attention_backend = "vllm"
    cache.pending = {"written": set(), "kv": {}}
    return cache


@pytest.mark.parametrize("layer", [-1, 2, True, 0.0, "0"])
def test_write_rejects_layer_outside_exact_integer_range(layer):
    cache = _validation_cache()
    value = torch.empty(9, 3, 4, dtype=torch.bfloat16)
    with pytest.raises((TypeError, ValueError), match="layer"):
        cache.write(layer, value, value)


@pytest.mark.parametrize(
    ("shape", "dtype", "device", "message"),
    [
        ((8, 3, 4), torch.bfloat16, "cpu", "shape"),
        ((9, 2, 4), torch.bfloat16, "cpu", "shape"),
        ((9, 3, 5), torch.bfloat16, "cpu", "shape"),
        ((9, 3, 4), torch.float32, "cpu", "dtype"),
        ((9, 3, 4), torch.bfloat16, "meta", "device"),
    ],
)
def test_write_rejects_kv_not_matching_exact_cache_contract(
    shape, dtype, device, message
):
    cache = _validation_cache()
    key = torch.empty(shape, dtype=dtype, device=device)
    value = torch.empty(9, 3, 4, dtype=torch.bfloat16)
    with pytest.raises((TypeError, ValueError), match=message):
        cache.write(0, key, value)


@pytest.mark.parametrize(
    ("layer", "shape", "dtype", "device", "message"),
    [
        (True, (9, 3, 4), torch.bfloat16, "cpu", "layer"),
        (2, (9, 3, 4), torch.bfloat16, "cpu", "layer"),
        (0, (8, 3, 4), torch.bfloat16, "cpu", "shape"),
        (0, (9, 3, 4), torch.float32, "cpu", "dtype"),
        (0, (9, 3, 4), torch.bfloat16, "meta", "device"),
    ],
)
def test_run_rejects_query_not_matching_exact_cache_contract(
    layer, shape, dtype, device, message
):
    cache = _validation_cache()
    cache.pending["written"].add(0)
    query = torch.empty(shape, dtype=dtype, device=device)
    with pytest.raises((TypeError, ValueError), match=message):
        cache.run(layer, query)


def test_commit_requires_exact_layer_id_set():
    cache = _validation_cache()
    cache.pending["written"] = {0, 2}
    with pytest.raises(RuntimeError, match="incomplete append"):
        cache.commit()


def test_run_requires_active_append_transaction():
    cache = _validation_cache()
    cache.pending = None
    query = torch.empty(9, 3, 4, dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="outside append transaction"):
        cache.run(0, query)


def test_explicit_vllm_cache_warms_partition_kernels_when_compile_is_false(
    monkeypatch,
):
    calls = []

    class FakeCache:
        def __init__(self, **kwargs):
            calls.append(("constructed", kwargs))
            self.attention_backend = kwargs["attention_backend"]

        def warmup_partitioned_attention(self):
            calls.append(("warmed", None))

    monkeypatch.setattr("lingbot_map2.aggregator.stream.PagedKVCache", FakeCache)
    stream = Stream.__new__(Stream)
    stream._offload_kv = False
    stream.model = SimpleNamespace(
        _compiled=None,
        attention_backend="vllm",
        config=SimpleNamespace(scale_frames=8, sliding_window=64, max_frames=1024),
    )
    key = torch.empty(1, 3, 8, 9, 4, dtype=torch.bfloat16)

    pool = stream._create_paged_cache([(key, key)], patches=9, device="cpu")

    assert pool.attention_backend == "vllm"
    assert [item[0] for item in calls] == ["constructed", "warmed"]
    assert calls[0][1]["patches"] == 4


def _assert_backend_matches_cache_logical_order(attention_backend):
    patches, special, heads, dim = 576, 5, 16, 64
    cache = PagedKVCache(
        layers=1,
        heads=heads,
        dim=dim,
        patches=patches,
        special=special,
        scale=2,
        window=2,
        capacity=8,
        device="cuda",
        attention_backend=attention_backend,
    )
    assert cache.attention_backend == attention_backend

    committed = []
    for index in range(2):
        key, value, _ = _frame(index, patches + special, heads, dim)
        cache.begin()
        cache.write(0, key, value)
        cache.commit()
        committed.append((key, value))

    key, value, query = _frame(2, patches + special, heads, dim)
    cache.begin()
    cache.write(0, key, value)
    actual = cache.run(0, query)
    expected = _reference(query, [*committed, (key, value)], special)

    assert actual.shape == query.shape
    assert actual.dtype == torch.bfloat16
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.002)


@requires_rocm
@requires_kernels
def test_aiter_backend_matches_cache_logical_order():
    _assert_backend_matches_cache_logical_order("aiter")


@requires_rocm
@requires_vllm
def test_vllm_backend_matches_cache_logical_order():
    _assert_backend_matches_cache_logical_order("vllm")


@requires_rocm
@requires_vllm
@requires_gfx90a
def test_explicit_rocm_vllm_exact_shape_selects_partitioned_and_reuses_workspace():
    cache = PagedKVCache(
        layers=1,
        heads=16,
        dim=64,
        patches=576,
        special=5,
        scale=8,
        window=64,
        capacity=1024,
        device="cuda",
        attention_backend="vllm",
    )
    assert cache.partition_workspace.max_context == 46011
    pointers = cache.partition_workspace.data_ptrs
    key, value, query = _frame(1, 581, 16, 64)
    cache.begin()
    cache.write(0, key, value)
    first = cache.run(0, query)
    second = cache.run(0, query)
    assert cache.last_attention_path == "vllm-partitioned"
    assert cache.partition_workspace.data_ptrs == pointers
    assert first.data_ptr() == second.data_ptr()
    assert torch.isfinite(second).all()


@requires_rocm
@requires_vllm
@requires_gfx90a
def test_partitioned_compile_warmup_covers_nine_and_ten_part_specializations():
    cache = PagedKVCache(
        layers=1,
        heads=16,
        dim=64,
        patches=576,
        special=5,
        scale=8,
        window=64,
        capacity=1024,
        device="cuda",
        attention_backend="vllm",
    )
    contexts = []

    def record(_q, _k, _v, _kc, _vc, _table, context, _workspace):
        contexts.append(context)

    cache.partitioned_attention = record
    assert cache.warmup_partitioned_attention()
    tail_tiles = {
        (context - 9 * cache.partition_context + 63) // 64
        for context in contexts
        if context >= cache.partition_scalar_min_context
    }
    assert contexts[:2] == [41472, 41476]
    assert tail_tiles == set(range(1, 72))
    assert max(contexts) <= cache.partition_workspace.max_context


@requires_rocm
@requires_vllm
def test_explicit_rocm_vllm_unsupported_shape_uses_installed_fallback():
    cache = PagedKVCache(
        layers=1,
        heads=8,
        dim=64,
        patches=576,
        capacity=8,
        device="cuda",
        attention_backend="vllm",
    )
    key, value, query = _frame(2, 581, 8, 64)
    cache.begin()
    cache.write(0, key, value)
    actual = cache.run(0, query)
    assert cache.last_attention_path == "vllm-fallback"
    torch.testing.assert_close(
        actual, _reference(query, [(key, value)], 5), atol=0.002, rtol=0.02
    )


@requires_rocm
@requires_vllm
def test_vllm_paged_rollback_retry_and_commit_only_writes():
    cache = PagedKVCache(
        layers=1,
        heads=16,
        dim=64,
        patches=576,
        capacity=8,
        device="cuda",
        attention_backend="vllm",
    )
    before = cache.pool[0].clone()
    key_a, value_a, query_a = _frame(10, 581, 16, 64)
    cache.begin()
    reserved = cache.pending["page"]
    cache.write(0, key_a, value_a)
    cache.run(0, query_a)
    torch.testing.assert_close(cache.pool[0], before, equal_nan=True)
    cache.rollback()
    key_b, value_b, _query_b = _frame(11, 581, 16, 64)
    cache.begin()
    assert cache.pending["page"] == reserved
    cache.write(0, key_b, value_b)
    cache.commit()
    cache.begin()
    key_c, value_c, query_c = _frame(12, 581, 16, 64)
    cache.write(0, key_c, value_c)
    actual = cache.run(0, query_c)
    torch.testing.assert_close(
        actual,
        _reference(query_c, [(key_b, value_b), (key_c, value_c)], 5),
        atol=0.002,
        rtol=0.02,
    )


@requires_rocm
@requires_vllm
def test_vllm_paged_incomplete_multilayer_commit_is_atomic():
    cache = PagedKVCache(
        layers=2,
        heads=16,
        dim=64,
        patches=576,
        capacity=8,
        device="cuda",
        attention_backend="vllm",
    )
    snapshots = [pool.clone() for pool in cache.pool]
    key, value, _ = _frame(20, 581, 16, 64)
    cache.begin()
    cache.write(0, key, value)
    with pytest.raises(RuntimeError, match="incomplete append"):
        cache.commit()
    assert cache.count == 0 and not cache.active
    for pool, snapshot in zip(cache.pool, snapshots):
        torch.testing.assert_close(pool, snapshot, equal_nan=True)
    cache.rollback()


@requires_rocm
@requires_vllm
def test_vllm_mid_commit_failure_preserves_logical_state_then_rolls_back_and_retries(
    monkeypatch,
):
    cache = PagedKVCache(
        layers=2,
        heads=16,
        dim=64,
        patches=576,
        capacity=8,
        device="cuda",
        attention_backend="vllm",
    )
    committed_key, committed_value, _ = _frame(19, 581, 16, 64)
    cache.begin()
    for layer in range(2):
        cache.write(layer, committed_key, committed_value)
    cache.commit()

    failed_key, failed_value, _ = _frame(21, 581, 16, 64)
    cache.begin()
    for layer in range(2):
        cache.write(layer, failed_key, failed_value)
    logical_before = (cache.count, list(cache.active), list(cache.free))
    original = cache._write_vllm
    calls = 0

    def fail_second(layer, layer_key, layer_value):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("injected mid-commit failure")
        return original(layer, layer_key, layer_value)

    monkeypatch.setattr(cache, "_write_vllm", fail_second)
    with pytest.raises(RuntimeError, match="injected mid-commit failure"):
        cache.commit()
    assert (cache.count, list(cache.active), list(cache.free)) == logical_before
    cache.rollback()

    monkeypatch.setattr(cache, "_write_vllm", original)
    retry_key, retry_value, _ = _frame(22, 581, 16, 64)
    cache.begin()
    for layer in range(2):
        cache.write(layer, retry_key, retry_value)
    cache.commit()
    assert cache.count == 2

    next_key, next_value, query = _frame(23, 581, 16, 64)
    cache.begin()
    for layer in range(2):
        cache.write(layer, next_key, next_value)
        actual = cache.run(layer, query)
        torch.testing.assert_close(
            actual,
            _reference(
                query,
                [
                    (committed_key, committed_value),
                    (retry_key, retry_value),
                    (next_key, next_value),
                ],
                5,
            ),
            atol=0.002,
            rtol=0.02,
        )


@requires_rocm
@requires_vllm
def test_vllm_paged_special_tokens_cross_page_boundary():
    cache = PagedKVCache(
        layers=1,
        heads=16,
        dim=64,
        patches=576,
        special=5,
        scale=2,
        window=2,
        capacity=130,
        device="cuda",
        attention_backend="vllm",
    )
    frames = []
    for index in range(116):
        key, value, _ = _frame(1000 + index, 581, 16, 64)
        cache.begin()
        cache.write(0, key, value)
        cache.commit()
        frames.append((key, value))
    key, value, query = _frame(2000, 581, 16, 64)
    cache.begin()
    cache.write(0, key, value)
    actual = cache.run(0, query)
    patch_frames = [frames[0], frames[1], frames[-1], (key, value)]
    all_frames = [*frames, (key, value)]
    keys = torch.cat(
        [*(item[0][5:] for item in patch_frames), *(item[0][:5] for item in all_frames)]
    )
    values = torch.cat(
        [*(item[1][5:] for item in patch_frames), *(item[1][:5] for item in all_frames)]
    )
    expected = torch.nn.functional.scaled_dot_product_attention(
        query.transpose(0, 1)[None],
        keys.transpose(0, 1)[None],
        values.transpose(0, 1)[None],
        is_causal=False,
    )[0].transpose(0, 1)
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected, atol=0.002, rtol=0.02)


@requires_rocm
@requires_vllm
def test_vllm_paged_sliding_window_evicts_only_patch_pages():
    cache = PagedKVCache(
        layers=1,
        heads=16,
        dim=64,
        patches=576,
        special=5,
        scale=1,
        window=2,
        capacity=8,
        device="cuda",
        attention_backend="vllm",
    )
    frames = []
    for index in range(4):
        key, value, _ = _frame(3000 + index, 581, 16, 64)
        cache.begin()
        cache.write(0, key, value)
        cache.commit()
        frames.append((key, value))
    key, value, query = _frame(4000, 581, 16, 64)
    cache.begin()
    cache.write(0, key, value)
    actual = cache.run(0, query)
    patch_frames = [frames[0], frames[-1], (key, value)]
    all_frames = [*frames, (key, value)]
    keys = torch.cat(
        [*(item[0][5:] for item in patch_frames), *(item[0][:5] for item in all_frames)]
    )
    values = torch.cat(
        [*(item[1][5:] for item in patch_frames), *(item[1][:5] for item in all_frames)]
    )
    expected = torch.nn.functional.scaled_dot_product_attention(
        query.transpose(0, 1)[None],
        keys.transpose(0, 1)[None],
        values.transpose(0, 1)[None],
        is_causal=False,
    )[0].transpose(0, 1)
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected, atol=0.002, rtol=0.02)


@requires_cuda
@requires_flashinfer
def test_flashinfer_backend_matches_cache_logical_order():
    _assert_backend_matches_cache_logical_order("flashinfer")
