from importlib import import_module

import pytest
import torch

from hcu_sglang.kernels.attention.qwen4_kv_fp4_e5m2 import quantize_qwen4_kv


pytestmark = pytest.mark.skipif(
    torch.version.hip is None or not torch.cuda.is_available(),
    reason="requires a HIP device",
)

HEAD_DIM = 256


@pytest.fixture(scope="module")
def fake_quant_compressed_kv():
    legacy = "sglang.kernels.ops.attention.dsv4.torch_quant"
    try:
        module = import_module(legacy)
    except ModuleNotFoundError as exc:
        if exc.name != legacy:
            raise
        module = import_module("sglang.kernels.ops.quantization.fp4_fake_quant")
    return module.fake_quant_compressed_kv


def reference_round_trip(tensor, cache_scale, fake_quant_compressed_kv):
    result = fake_quant_compressed_kv(tensor)
    result.div_(cache_scale)
    return result.to(torch.float8_e5m2)


def assert_fp8_bytes(actual, expected, label):
    assert actual.dtype == torch.float8_e5m2
    assert actual.shape == expected.shape
    actual_bytes = actual.contiguous().view(torch.uint8)
    expected_bytes = expected.contiguous().view(torch.uint8)
    different = (actual_bytes != expected_bytes).nonzero()
    if different.numel():
        index = tuple(different[0].tolist())
        pytest.fail(
            f"{label}: {different.shape[0]} mismatches, first at {index}: "
            f"got {actual_bytes[index].item():#04x}, expected {expected_bytes[index].item():#04x}"
        )


def compare(key, value, k_scale, v_scale, reference):
    key_bits = key.contiguous().view(torch.int16).clone()
    value_bits = value.contiguous().view(torch.int16).clone()
    k_out, v_out = quantize_qwen4_kv(key, value, k_scale=k_scale, v_scale=v_scale)
    assert torch.equal(key.contiguous().view(torch.int16), key_bits)
    assert torch.equal(value.contiguous().view(torch.int16), value_bits)
    assert_fp8_bytes(k_out, reference_round_trip(key, k_scale, reference), "K")
    assert_fp8_bytes(v_out, reference_round_trip(value, v_scale, reference), "V")


@pytest.mark.parametrize(
    ("rows", "qkv_view", "k_scale", "v_scale"),
    [(1, False, 1.0, 1.0), (3, False, 0.37, 1.75),
     (128, True, 1.0, 1.0), (129, True, 0.83, 1.125)],
)
def test_random_kv_bytes(fake_quant_compressed_kv, rows, qkv_view, k_scale, v_scale):
    generator = torch.Generator(device="cuda").manual_seed(413 + rows)
    if qkv_view:
        packed = torch.randn(
            rows, 4608, device="cuda", dtype=torch.bfloat16, generator=generator
        )
        _, key, value = packed.split((4096, HEAD_DIM, HEAD_DIM), dim=-1)
        key, value = key.unsqueeze(1), value.unsqueeze(1)
    else:
        key, value = torch.randn(
            2, rows, HEAD_DIM, device="cuda", dtype=torch.bfloat16, generator=generator
        )
    compare(key, value, k_scale, v_scale, fake_quant_compressed_kv)


def test_e2m1_midpoints_and_e4m3_scale_boundaries(fake_quant_compressed_kv):
    scales = (2.0 ** -24, 2.0 ** -15, 2.0 ** -9, 3.0 * 2.0 ** -10,
              2.0 ** -6, 0.9375, 1.0, 1.0625, 1.1875, 1.25, 240.0,
              416.0, 432.0, 448.0, 512.0, 4096.0)
    points = (0.0, -0.0, 0.25, -0.25, 0.75, -0.75, 1.25, -1.25,
              1.75, -1.75, 2.5, -2.5, 3.5, 5.0, -5.0, 6.0)
    key = torch.tensor(
        [[scale * point for point in points] for scale in scales], dtype=torch.bfloat16
    ).reshape(1, 1, HEAD_DIM).cuda()
    value = key.roll(16, dims=-1).neg()
    compare(key, value, 1.0, 0.03125, fake_quant_compressed_kv)


def test_all_finite_bf16_bit_patterns(fake_quant_compressed_kv):
    positive = torch.arange(0x7F80, dtype=torch.int32)
    bits = torch.cat((positive, positive | 0x8000)).to(torch.int16)
    key = bits.view(torch.bfloat16).reshape(-1, HEAD_DIM).cuda()
    value = key.roll(1, dims=-1).flip(0)
    compare(key, value, 1.0, 0.83, fake_quant_compressed_kv)

def test_nonfinite_bf16_inputs(fake_quant_compressed_kv):
    codes = (0x0000, 0x8000, 0x7F80, 0xFF80, 0x7FC0, 0xFFC0, 0x7F81, 0xFF81)
    key = torch.ones((1, HEAD_DIM), device="cuda", dtype=torch.bfloat16)
    bits = key.view(torch.int16)
    for group, code in enumerate(codes):
        bits[0, group * 16] = code if code < 0x8000 else code - 0x10000
    value = key.roll(9, dims=-1)
    compare(key, value, 1.0, 0.83, fake_quant_compressed_kv)

def test_cuda_graph_replay_with_changed_inputs(fake_quant_compressed_kv):
    generator = torch.Generator(device="cuda").manual_seed(207)
    packed = torch.randn((128, 4608), device="cuda", dtype=torch.bfloat16, generator=generator)
    _, key, value = packed.split((4096, HEAD_DIM, HEAD_DIM), dim=-1)
    key, value = key.unsqueeze(1), value.unsqueeze(1)
    k_scale, v_scale = 1.0, 0.83

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        quantize_qwen4_kv(key, value, k_scale=k_scale, v_scale=v_scale)
    torch.cuda.current_stream().wait_stream(stream)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        k_out, v_out = quantize_qwen4_kv(key, value, k_scale=k_scale, v_scale=v_scale)
    for std in (0.75, 2.0):
        packed.normal_(std=std, generator=generator)
        graph.replay()
        assert_fp8_bytes(k_out, reference_round_trip(key, k_scale, fake_quant_compressed_kv), "Graph K")
        assert_fp8_bytes(v_out, reference_round_trip(value, v_scale, fake_quant_compressed_kv), "Graph V")
