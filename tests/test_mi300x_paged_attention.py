import pytest
import torch


@pytest.mark.skipif(
    torch.version.hip is None or not torch.cuda.is_available(),
    reason="requires a ROCm GPU",
)
@pytest.mark.parametrize("head_major", [False, True])
def test_mi300x_partition_tail_and_page_order(head_major):
    props = torch.cuda.get_device_properties(0)
    if not props.gcnArchName.startswith("gfx942"):
        pytest.skip("requires gfx942")
    from lingbot_map2.layers.rocm_paged_attention import PagedAttention

    rng = torch.Generator(device="cuda").manual_seed(42)
    q = torch.randn((581, 16, 64), generator=rng, device="cuda", dtype=torch.bfloat16)
    kv = torch.randn(
        (15, 2, 576, 16, 64), generator=rng, device="cuda", dtype=torch.bfloat16
    )
    pages = torch.randperm(15, generator=rng, device="cuda", dtype=torch.int32)
    attention = PagedAttention(15, torch.device("cuda:0"))
    if head_major:
        kv = attention.pool(kv.shape, device=kv.device, dtype=kv.dtype).copy_(kv)
        assert kv.stride(2) == kv.shape[-1]
    boundary = attention.part_pages
    for count, tail in (
        (1, 1),
        (boundary, 576),
        (boundary + 1, 1),
        (boundary + 1, 575),
    ):
        selected = kv.index_select(0, pages[:count])
        length = (count - 1) * 576 + tail
        key = selected[:, 0].flatten(0, 1)[:length]
        value = selected[:, 1].flatten(0, 1)[:length]
        expected = torch.nn.functional.scaled_dot_product_attention(
            q.transpose(0, 1)[None],
            key.transpose(0, 1)[None],
            value.transpose(0, 1)[None],
        )[0].transpose(0, 1)
        actual = attention.run(q, kv, pages, count, tail)
        torch.testing.assert_close(actual, expected, atol=0.005, rtol=0)

    # A temporal special-token write can cross a physical page boundary.
    # Graph mode supplies Q/K/V with the five special tokens first.
    graph_pages = torch.tensor([3, 4, 5], device="cuda", dtype=torch.int32)
    meta = torch.tensor([3, 4, 3, 4 * 576 + 575], device="cuda", dtype=torch.int32)
    key = torch.randn((16, 581, 64), generator=rng, device="cuda", dtype=q.dtype)
    value = torch.randn((16, 581, 64), generator=rng, device="cuda", dtype=q.dtype)
    packed_pool = kv.clone()
    natural_pool = kv.clone()
    packed = attention.run_graph(q, key, value, packed_pool, graph_pages, meta)
    natural_q = torch.roll(q.transpose(0, 1).contiguous(), 5, dims=1).transpose(0, 1)
    natural = attention.run_graph(
        natural_q,
        key.roll(5, dims=1),
        value.roll(5, dims=1),
        natural_pool,
        graph_pages,
        meta,
        specials_first=True,
    )
    torch.testing.assert_close(natural_pool, packed_pool, atol=0, rtol=0)
    torch.testing.assert_close(natural, packed.roll(5, dims=0), atol=0.005, rtol=0)
