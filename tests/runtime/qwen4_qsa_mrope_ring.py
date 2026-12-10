import pytest
import torch

from hcu_sglang.kernels.attention.qwen4_qsa_mrope_ring import prepare_qsa_verify


pytestmark = pytest.mark.skipif(
    torch.version.hip is None or not torch.cuda.is_available(),
    reason="requires a HIP device",
)

HEAD_DIM = 128
QUERY_HEADS = 4
RING_SIZE = 8
GROUP_SIZE = 4
POSITION_CAPACITY = 1024
EPS = 1e-6


def rope_positions(logical, requests):
    return torch.stack(
        [(logical * multiplier + requests * offset + 7) % POSITION_CAPACITY
         for multiplier, offset in ((1, 2), (3, 5), (7, 11))]
    ).long()


def verify_metadata(requests, prefixes):
    offsets = torch.arange(GROUP_SIZE, device=requests.device)
    real = requests[:, None] > 0
    logical = torch.where(real, prefixes[:, None] + offsets, 0)
    req = requests[:, None].expand_as(logical)
    state = req * RING_SIZE + logical % RING_SIZE
    member_positions = (logical[..., None] - offsets.flip(0)).clamp_min(0)
    group = req[..., None] * RING_SIZE + member_positions % RING_SIZE
    boundary = real & ((logical + 1) % GROUP_SIZE == 0)
    write = torch.where(boundary, req * 32 + logical // GROUP_SIZE, 0)
    return (
        rope_positions(logical.flatten(), req.flatten()),
        state.flatten().long(),
        group.reshape(-1, GROUP_SIZE).int(),
        write.flatten().int(),
    )


def apply_mrope(normalized, positions, cache):
    from sglang.kernels.ops.attention.mrope import apply_interleaved_rope_triton
    from sglang.srt.layers.rotary_embedding.utils import apply_rotary_emb

    cos, sin = cache[positions].chunk(2, dim=-1)
    sections = [11, 11, 10]
    rotated = apply_rotary_emb(
        normalized[..., :64],
        apply_interleaved_rope_triton(cos, sections),
        apply_interleaved_rope_triton(sin, sections),
        is_neox_style=True,
    )
    return torch.cat((rotated, normalized[..., 64:]), dim=-1)


def reference(qk, positions, cache, q_weight, k_weight, state, groups, write, buffers):
    from sgl_kernel import gemma_rmsnorm
    from sglang.srt.layers.attention.qsa.kernel import average_pool_qsa_keys

    key_ring, rope_ring, compressed = buffers
    query, key = qk.split((QUERY_HEADS * HEAD_DIM, HEAD_DIM), dim=-1)
    query = gemma_rmsnorm(
        query.reshape(-1, HEAD_DIM).contiguous(), q_weight, eps=EPS
    ).reshape(-1, QUERY_HEADS, HEAD_DIM)
    valid_state = state >= RING_SIZE
    key_ring[state[valid_state]] = key[valid_state].unsqueeze(1)
    rope_ring[state[valid_state]] = positions.transpose(0, 1)[valid_state]

    groups = groups.long()
    pooled = average_pool_qsa_keys(key_ring[groups])
    normalized = gemma_rmsnorm(pooled.view(-1, HEAD_DIM), k_weight, eps=EPS).unsqueeze(1)
    first_member_positions = rope_ring[groups[:, 0]].transpose(0, 1)
    keys = apply_mrope(normalized, first_member_positions, cache)
    valid_write = write > 0
    compressed[write[valid_write].long()] = keys[valid_write]
    return apply_mrope(query, positions, cache)


def assert_bf16_bits(actual, expected, label):
    assert actual.shape == expected.shape
    assert actual.dtype == torch.bfloat16
    got = actual.contiguous().view(torch.int16)
    want = expected.contiguous().view(torch.int16)
    different = (got != want).nonzero()
    if different.numel():
        idx = tuple(different[0].tolist())
        pytest.fail(
            f"{label}: {different.shape[0]} mismatches, first at {idx}: "
            f"got {got[idx].item() & 0xffff:#06x}, expected {want[idx].item() & 0xffff:#06x}"
        )


def compare(qk, cache, weights, metadata, actual_buffers, expected_buffers):
    positions, state, groups, write = metadata
    input_bits = qk.contiguous().view(torch.int16).clone()
    actual = prepare_qsa_verify(
        qk, positions, cache, *weights, state, groups, write, *actual_buffers, eps=EPS
    )
    assert torch.equal(input_bits, qk.contiguous().view(torch.int16))
    expected = reference(qk, positions, cache, *weights, state, groups, write, expected_buffers)
    assert_outputs(actual, expected, actual_buffers, expected_buffers)


def assert_outputs(actual, expected, actual_buffers, expected_buffers):
    assert_bf16_bits(actual, expected, "query")
    assert_bf16_bits(actual_buffers[0], expected_buffers[0], "key ring")
    torch.testing.assert_close(actual_buffers[1], expected_buffers[1], rtol=0, atol=0)
    assert_bf16_bits(actual_buffers[2], expected_buffers[2], "compressed keys")


def make_fixture(requests, prefixes, generator, weight_dtype):
    capacity = 49
    shape = (capacity * RING_SIZE, 1, HEAD_DIM)
    key = torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=generator)
    slots = torch.arange(shape[0], device="cuda", dtype=torch.int64)
    req_by_slot = slots // RING_SIZE
    prefix_by_req = torch.zeros(capacity, device="cuda", dtype=torch.int64)
    real = requests > 0
    prefix_by_req[requests[real]] = prefixes[real]
    prefix_by_slot = prefix_by_req[req_by_slot]
    slot_pos = prefix_by_slot - 1 - (prefix_by_slot - 1 - slots % RING_SIZE) % RING_SIZE
    rope = rope_positions(slot_pos, req_by_slot).transpose(0, 1).contiguous()
    compressed = torch.randn(
        capacity * 32, 1, HEAD_DIM, device="cuda", dtype=torch.bfloat16, generator=generator
    )
    cache = torch.randn(POSITION_CAPACITY, 64, device="cuda", generator=generator)
    weights = tuple(
        torch.randn(HEAD_DIM, device="cuda", generator=generator)
        .mul_(0.2).to(weight_dtype)
        for _ in range(2)
    )
    buffers = (key, rope, compressed)
    return cache, weights, buffers, tuple(tensor.clone() for tensor in buffers)


@pytest.mark.parametrize(
    ("qkv_view", "weight_dtype", "padding"),
    [(False, torch.bfloat16, 0), (True, torch.float32, 4)],
)
def test_verify_preserves_live_ring_across_two_speculative_steps(qkv_view, weight_dtype, padding):
    generator = torch.Generator(device="cuda").manual_seed(728 + padding)
    index = torch.arange(32, device="cuda", dtype=torch.int64)
    requests = index + index // 2 + 1
    if padding:
        requests[-padding:] = 0
    prefixes = 32 + index % RING_SIZE
    cache, weights, actual, expected = make_fixture(requests, prefixes, generator, weight_dtype)
    rows = requests.numel() * GROUP_SIZE
    for _ in range(2):
        width = 5248 if qkv_view else 640
        qk = torch.randn(rows, width, device="cuda", dtype=torch.bfloat16, generator=generator)
        if qkv_view:
            qk = qk[:, 4608:]
        compare(qk, cache, weights, verify_metadata(requests, prefixes), actual, expected)
        prefixes = prefixes + 1 + (requests // 2) % GROUP_SIZE


def test_pooling_preserves_torch_rounding_order():
    generator = torch.Generator(device="cuda").manual_seed(318)
    requests = torch.tensor([1], device="cuda", dtype=torch.int64)
    prefixes = torch.tensor([32], device="cuda", dtype=torch.int64)
    cache, weights, actual, expected = make_fixture(requests, prefixes, generator, torch.bfloat16)
    qk = torch.randn(GROUP_SIZE, 640, device="cuda", dtype=torch.bfloat16, generator=generator)
    qk[:, 512] = torch.tensor(
        [2**24, 1, -(2**24), 3], device="cuda", dtype=torch.bfloat16
    )
    compare(qk, cache, weights, verify_metadata(requests, prefixes), actual, expected)


def test_verify_graph_replay_with_changed_positions_slots_and_keys():
    generator = torch.Generator(device="cuda").manual_seed(1060)
    index = torch.arange(32, device="cuda", dtype=torch.int64)
    requests = index + index // 2 + 1
    requests[-4:] = 0
    prefixes = index % RING_SIZE
    cache, weights, actual_buffers, expected_buffers = make_fixture(
        requests, prefixes, generator, torch.bfloat16
    )
    qk = torch.randn(128, 5248, device="cuda", dtype=torch.bfloat16, generator=generator)[:, 4608:]
    metadata = verify_metadata(requests, prefixes)
    scratch = tuple(buffer.clone() for buffer in actual_buffers)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        prepare_qsa_verify(qk, metadata[0], cache, *weights, *metadata[1:], *scratch)
    torch.cuda.current_stream().wait_stream(stream)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        actual = prepare_qsa_verify(qk, metadata[0], cache, *weights, *metadata[1:], *actual_buffers)
    for actual_buffer, expected_buffer in zip(actual_buffers, expected_buffers):
        actual_buffer.copy_(expected_buffer)

    for scale in (0.5, 2.0, 1.0):
        qk.normal_(std=scale, generator=generator)
        for target, updated in zip(metadata, verify_metadata(requests, prefixes)):
            target.copy_(updated)
        graph.replay()
        expected = reference(qk, metadata[0], cache, *weights, *metadata[1:], expected_buffers)
        assert_outputs(actual, expected, actual_buffers, expected_buffers)
        prefixes = prefixes + 1 + index % GROUP_SIZE
