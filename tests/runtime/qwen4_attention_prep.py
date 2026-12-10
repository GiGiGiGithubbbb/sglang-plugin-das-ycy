import pytest
import torch

from hcu_sglang.kernels.attention.qwen4_attention_prep import prepare_qwen4_verify
from hcu_sglang.kernels.attention.qwen4_qkvg_qsa import (
    pack_qkvg_qsa_weights,
    project_qkvg_qsa_packed,
)

from qwen4_kv_fp4_e5m2 import (
    assert_fp8_bytes,
    fake_quant_compressed_kv,
    reference_round_trip,
)
from qwen4_qsa_mrope_ring import (
    assert_bf16_bits,
    assert_outputs as assert_qsa_outputs,
    make_fixture as make_qsa_fixture,
    reference as qsa_reference,
    verify_metadata,
)


pytestmark = pytest.mark.skipif(
    torch.version.hip is None or not torch.cuda.is_available(),
    reason="requires a HIP device",
)

EPS = 1e-6
K_SCALE = 0.83
V_SCALE = 1.75
BATCH = 32
ROWS = 4 * BATCH
MAIN_HEAD_DIM = 256
MAIN_QUERY_HEADS = 8
MAIN_KV_HEADS = 1
GATE_END = 4096
KEY_END = 4352
MAIN_END = 4608
PACKED_WIDTH = 5248
HIDDEN_SIZE = 2048


def setup_verify(generator):
    index = torch.arange(BATCH, device="cuda", dtype=torch.int64)
    requests = index + index // 2 + 1
    requests[-4:] = 0
    prefixes = 32 + index % 8
    cache, index_weights, actual_buffers, expected_buffers = make_qsa_fixture(
        requests, prefixes, generator, torch.bfloat16
    )
    main_weights = tuple(
        torch.randn(MAIN_HEAD_DIM, device="cuda", generator=generator)
        .mul_(0.2).to(torch.bfloat16)
        for _ in range(2)
    )
    return requests, prefixes, cache, (*main_weights, *index_weights), actual_buffers, expected_buffers


def run_fused(projected, cache, weights, metadata, buffers, **main_cache):
    positions, state, groups, write = metadata
    return prepare_qwen4_verify(
        projected,
        positions,
        cache,
        *weights,
        state,
        groups,
        write,
        *buffers,
        main_eps=EPS,
        qsa_eps=EPS,
        k_scale=K_SCALE,
        v_scale=V_SCALE,
        **main_cache,
    )


def check_outputs(actual, projected, cache, weights, metadata, buffers, expected, fp4):
    from sglang.kernels.ops.attention.fused_qk_rmsnorm_rope_gate import (
        fused_qk_gemma_rmsnorm_rope_gate,
    )

    positions, state, groups, write = metadata
    q_weight, k_weight, index_q_weight, index_k_weight = weights
    axis_map = torch.arange(32, device=projected.device, dtype=torch.int32).remainder(3)
    query, key, gate = fused_qk_gemma_rmsnorm_rope_gate(
        projected[:, :GATE_END],
        projected[:, GATE_END:KEY_END],
        q_weight,
        k_weight,
        cache,
        positions,
        EPS,
        MAIN_QUERY_HEADS,
        MAIN_KV_HEADS,
        MAIN_HEAD_DIM,
        64,
        has_gate=True,
        mrope_axis_map=axis_map,
    )
    assert_bf16_bits(actual.query, query.reshape(-1, MAIN_QUERY_HEADS, MAIN_HEAD_DIM), "main Q")
    assert_bf16_bits(actual.gate, gate.reshape(-1, MAIN_QUERY_HEADS * MAIN_HEAD_DIM), "main gate")
    key = key.reshape(-1, MAIN_KV_HEADS, MAIN_HEAD_DIM)
    value = projected[:, KEY_END:MAIN_END].reshape(-1, MAIN_KV_HEADS, MAIN_HEAD_DIM)
    assert_fp8_bytes(actual.key, reference_round_trip(key, K_SCALE, fp4), "main FP8 K")
    assert_fp8_bytes(actual.value, reference_round_trip(value, V_SCALE, fp4), "main FP8 V")
    index_query = qsa_reference(
        projected[:, MAIN_END:],
        positions,
        cache,
        index_q_weight,
        index_k_weight,
        state,
        groups,
        write,
        expected,
    )
    assert_qsa_outputs(actual.index_query, index_query, buffers, expected)


def make_projection_inputs(generator):
    hidden = torch.randn(
        ROWS, HIDDEN_SIZE, device="cuda", dtype=torch.bfloat16, generator=generator
    )
    main_weight = torch.randn(
        MAIN_END, HIDDEN_SIZE, device="cuda", dtype=torch.bfloat16, generator=generator
    ).mul_(HIDDEN_SIZE ** -0.5)
    index_weight = torch.randn(
        PACKED_WIDTH - MAIN_END, HIDDEN_SIZE, device="cuda", dtype=torch.bfloat16, generator=generator
    ).mul_(HIDDEN_SIZE ** -0.5)
    return hidden, pack_qkvg_qsa_weights(main_weight, index_weight)


def test_fused_preparation_consumes_packed_projection(fake_quant_compressed_kv):
    generator = torch.Generator(device="cuda").manual_seed(1948)
    requests, prefixes, cache, weights, buffers, expected = setup_verify(generator)
    hidden, packed_weight = make_projection_inputs(generator)
    projected = project_qkvg_qsa_packed(hidden, packed_weight)
    projected_bits = projected.view(torch.int16).clone()
    metadata = verify_metadata(requests, prefixes)
    actual = run_fused(projected, cache, weights, metadata, buffers)
    assert torch.equal(projected.view(torch.int16), projected_bits)
    check_outputs(actual, projected, cache, weights, metadata, buffers, expected,
                  fake_quant_compressed_kv)


def test_main_mrope_preserves_separate_products(fake_quant_compressed_kv):
    generator = torch.Generator(device="cuda").manual_seed(2026)
    requests, prefixes, cache, weights, buffers, expected = setup_verify(generator)
    projected = torch.ones(ROWS, PACKED_WIDTH, device="cuda", dtype=torch.bfloat16)
    weights[0].zero_()
    weights[0][0] = 0.5
    metadata = verify_metadata(requests, prefixes)
    position = metadata[0][0, 0:1]
    cache[position, 0] = 1.0 + 2.0**-23
    cache[position, 32] = 1.5 + 2.0**-22

    actual = run_fused(projected, cache, weights, metadata, buffers)
    assert actual.query[0, 0, 0].item() == 0.0
    check_outputs(actual, projected, cache, weights, metadata, buffers, expected,
                  fake_quant_compressed_kv)


def test_fused_preparation_graph_replay_with_dynamic_ring(fake_quant_compressed_kv):
    generator = torch.Generator(device="cuda").manual_seed(2048)
    requests, prefixes, cache, weights, buffers, expected = setup_verify(generator)
    hidden, packed_weight = make_projection_inputs(generator)
    metadata = verify_metadata(requests, prefixes)
    scratch = tuple(buffer.clone() for buffer in buffers)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        projected = project_qkvg_qsa_packed(hidden, packed_weight)
        run_fused(projected, cache, weights, metadata, scratch)
    torch.cuda.current_stream().wait_stream(stream)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        projected = project_qkvg_qsa_packed(hidden, packed_weight)
        actual = run_fused(projected, cache, weights, metadata, buffers)
    for buffer, baseline in zip(buffers, expected):
        buffer.copy_(baseline)

    prefix_advance = 1 + torch.arange(BATCH, device="cuda", dtype=torch.int64) % 4
    previous_projection = None
    for scale in (0.5, 2.0, 1.0):
        hidden.normal_(std=scale, generator=generator)
        for target, updated in zip(metadata, verify_metadata(requests, prefixes)):
            target.copy_(updated)
        graph.replay()
        if previous_projection is not None:
            assert not torch.equal(projected.view(torch.int16), previous_projection)
        previous_projection = projected.view(torch.int16).clone()
        check_outputs(actual, projected, cache, weights, metadata, buffers, expected,
                      fake_quant_compressed_kv)
        prefixes = prefixes + prefix_advance


@pytest.mark.parametrize("backing,location_dtype", [
    (torch.uint8, torch.int64),
    (torch.float8_e5m2, torch.int32),
])
def test_main_cache_direct_write_and_changed_graph_slots(backing, location_dtype):
    from sglang.kernels.ops.kvcache.kvcache import store_cache

    generator = torch.Generator(device="cuda").manual_seed(830)
    requests, prefixes, cache, weights, actual_qsa, reference_qsa = setup_verify(generator)
    metadata = verify_metadata(requests, prefixes)
    projected = torch.randn(ROWS, PACKED_WIDTH, device="cuda", dtype=torch.bfloat16, generator=generator)
    capacity = 1025
    actual_cache = [
        torch.randint(0, 256, (capacity, 1, 256), device="cuda", dtype=torch.uint8,
                      generator=generator).view(backing)
        for _ in range(2)
    ]
    reference_cache = [buffer.clone() for buffer in actual_cache]
    locations = torch.zeros(ROWS, 2, device="cuda", dtype=location_dtype)[:, 0]
    padding_rows = (requests == 0).repeat_interleave(4)

    def change_locations():
        slots = 1 + torch.randperm(capacity - 1, device="cuda", generator=generator)[:ROWS]
        locations.copy_(torch.where(padding_rows, 0, slots))

    def direct():
        return run_fused(
            projected, cache, weights, metadata, actual_qsa,
            out_cache_loc=locations, key_cache=actual_cache[0], value_cache=actual_cache[1],
        )

    def compare(outputs):
        temp = run_fused(projected, cache, weights, metadata, reference_qsa)
        store_cache(
            temp.key.view(torch.uint8).reshape(ROWS, 256),
            temp.value.view(torch.uint8).reshape(ROWS, 256),
            reference_cache[0].view(torch.uint8).reshape(capacity, 256),
            reference_cache[1].view(torch.uint8).reshape(capacity, 256),
            locations, row_bytes=256, v_row_bytes=256, size_limit=capacity,
        )
        assert outputs.key is actual_cache[0] and outputs.value is actual_cache[1]
        for actual, expected in zip(actual_cache, reference_cache):
            assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
        assert_bf16_bits(outputs.query, temp.query, "direct-write main Q")
        assert_bf16_bits(outputs.gate, temp.gate, "direct-write main gate")
        assert_qsa_outputs(outputs.index_query, temp.index_query, actual_qsa, reference_qsa)

    change_locations()
    compare(direct())
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.graph(graph, stream=stream):
        outputs = direct()
    torch.cuda.current_stream().wait_stream(stream)
    for actual, expected in zip((*actual_cache, *actual_qsa), (*reference_cache, *reference_qsa)):
        actual.copy_(expected)
    for _ in range(3):
        prefixes = prefixes + 1 + torch.arange(BATCH, device="cuda") % 4
        for target, updated in zip(metadata, verify_metadata(requests, prefixes)):
            target.copy_(updated)
        change_locations()
        projected.normal_(generator=generator)
        graph.replay()
        compare(outputs)
