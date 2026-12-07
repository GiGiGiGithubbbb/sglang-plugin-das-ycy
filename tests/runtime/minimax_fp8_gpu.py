import importlib.util
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import torch

from hcu_sglang.environ import register_envs

register_envs()

from hcu_sglang.layers.attention import minimax_fp8_decode as decode
from hcu_sglang.layers.attention import minimax_fp8_prefill as prefill
from hcu_sglang.layers.moe.m3_masked_quant import silu_mul_masked_channel_quant


def load_reference(mode):
    root = Path(os.environ["HCU_M3_REFERENCE"])
    path = root / ("python/sglang/kernels/ops/attention/minimax_sparse/%s/topk_sparse.py" % mode)
    name = "sglang.kernels.ops.attention.minimax_sparse.%s.m3_alignment_reference" % mode
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def inputs(mode, heads, kv_heads):
    lengths = [129, 257]
    prefixes = [64, 254]
    width = 512
    rows = 2 if mode == "decode" else sum(length - prefix for length, prefix in zip(lengths, prefixes))
    q = torch.randn(rows, heads, 128, device="cuda", dtype=torch.bfloat16).to(torch.float8_e4m3fn)
    k = torch.randn(2 * width, kv_heads, 128, device="cuda", dtype=torch.bfloat16).to(torch.float8_e4m3fn)
    v = torch.randn_like(k.float()).to(torch.float8_e4m3fn)
    mapping = torch.stack([torch.randperm(width, device="cuda") + i * width for i in range(2)]).int()
    topk = torch.tensor([0, 1, 2, 3], device="cuda", dtype=torch.int32)
    common = dict(q=q, k_cache=k, v_cache=v, sink=None, req_to_token=mapping,
                  slot_ids=torch.arange(2, device="cuda", dtype=torch.int64),
                  seq_lens=torch.tensor(lengths, device="cuda", dtype=torch.int32),
                  q_scale=1.3, k_scale=0.7, v_scale=2.0)
    if mode == "decode":
        common.update(block_size=128, topk_idx=topk.view(1, 1, 4).expand(kv_heads, 2, 4).contiguous())
        for batch, length in enumerate(lengths):
            common["topk_idx"][:, batch, (length + 127) // 128:] = -1
    else:
        q_lengths = [length - prefix for length, prefix in zip(lengths, prefixes)]
        total = sum(q_lengths)
        common.update(block_size_q=1, block_size_k=128,
                      topk_idx=topk.view(1, 1, 4).expand(kv_heads, total, 4).contiguous(),
                      cu_seqlens=torch.tensor([0, q_lengths[0], total], device="cuda", dtype=torch.int32),
                      prefix_lens=torch.tensor(prefixes, device="cuda", dtype=torch.int32),
                      max_seqlen_q=max(q_lengths),
                      cu_seqblocks_q=torch.tensor([0, q_lengths[0], total], device="cuda", dtype=torch.int32),
                      max_seqblock_q=max(q_lengths))
    return common


def dense_reference(values, mode):
    q = values["q"].float() * values["q_scale"]
    group = q.shape[1] // values["k_cache"].shape[1]
    k = values["k_cache"].float().repeat_interleave(group, dim=1) * values["k_scale"]
    v = values["v_cache"].float().repeat_interleave(group, dim=1) * values["v_scale"]
    outputs = []
    cursor = 0
    for batch, length in enumerate(values["seq_lens"].tolist()):
        prefix = 0 if mode == "decode" else int(values["prefix_lens"][batch])
        q_rows = 1 if mode == "decode" else length - prefix
        slots = values["req_to_token"][batch, :length].long()
        logits = torch.einsum("qhd,khd->qhk", q[cursor:cursor + q_rows], k[slots]) / (128 ** .5)
        if mode == "prefill":
            mask = torch.arange(length, device="cuda")[None, :] <= (
                prefix + torch.arange(q_rows, device="cuda")[:, None])
            logits.masked_fill_(~mask[:, None, :], float("-inf"))
        outputs.append(torch.einsum("qhk,khd->qhd", logits.softmax(-1), v[slots]))
        cursor += q_rows
    return torch.cat(outputs)


@unittest.skipUnless(os.environ.get("HCU_PLUGIN_RUN_GPU_TESTS") == "1", "explicit HCU opt-in required")
class MinimaxDeviceTests(unittest.TestCase):
    def test_contiguous_oai_activation_quantization(self):
        from hcu_sglang.layers.moe.deepep_fp8 import _fused_silu_mul_quant_contiguous

        config = SimpleNamespace(gemm1_alpha=1.702, gemm1_beta=1.0, gemm1_clamp_limit=7.0,
                                 gate_up_interleaved=False, swiglu_limit=None)
        x = torch.randn(17, 6144, device="cuda", dtype=torch.bfloat16)

        def run():
            return _fused_silu_mul_quant_contiguous(x, config)

        def check(q, scale):
            gate, up = x.float().chunk(2, -1)
            gate = gate.clamp(max=7.0)
            activation = (gate * torch.sigmoid(1.702 * gate) * (up.clamp(-7.0, 7.0) + 1)).bfloat16().float()
            expected_scale = activation.abs().amax(-1, keepdim=True) / 448.0
            torch.testing.assert_close(scale, expected_scale, rtol=1e-5, atol=1e-8)
            expected = (activation / expected_scale).clamp(-448, 448).to(torch.float8_e4m3fn).float() * expected_scale
            torch.testing.assert_close(q.float() * scale, expected, rtol=.13, atol=.03)

        check(*run())
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            q, scale = run()
        for magnitude in (.25, 2.0, 7.0):
            x.copy_(torch.randn_like(x) * magnitude)
            graph.replay()
            check(q, scale)
        print("M3 NORMAL OAI activation/per-token FP8: FP32 oracle and changed-input Graph passed", flush=True)

    def test_public_per_token_quantization(self):
        from sglang.kernels.ops.quantization import fp8_kernel

        for shape in ((1, 6144), (17, 3072)):
            with self.subTest(shape=shape):
                x = torch.randn(shape, device="cuda", dtype=torch.bfloat16)

                def run():
                    return fp8_kernel.sglang_per_token_quant_fp8(x, dtype=torch.float8_e4m3fn)

                q, scale = run()
                self.assertEqual(q.dtype, torch.float8_e4m3fn)
                self.assertEqual(q.shape, x.shape)
                self.assertEqual(scale.shape, (shape[0], 1))
                expected_scale = x.float().abs().amax(-1, keepdim=True) / 448.0
                torch.testing.assert_close(scale, expected_scale, rtol=1e-5, atol=1e-8)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    captured_q, captured_scale = run()
                for magnitude in (.25, 2.0, 7.0):
                    x.copy_(torch.randn_like(x) * magnitude)
                    graph.replay()
                    eager_q, eager_scale = run()
                    torch.testing.assert_close(captured_q.float(), eager_q.float(), rtol=0, atol=0)
                    torch.testing.assert_close(captured_scale, eager_scale, rtol=0, atol=0)
                    reference_scale = x.float().abs().amax(-1, keepdim=True) / 448.0
                    torch.testing.assert_close(captured_scale, reference_scale, rtol=1e-5, atol=1e-8)
                print("M3 public per-token FP8 %s: scale and changed-input Graph passed" % (shape,), flush=True)

    def test_attention_source_parity_dense_oracle_and_graph(self):
        torch.manual_seed(42)
        for mode, owned in (("decode", decode.flash_decode_with_gqa_share_sparse),
                            ("prefill", prefill.flash_prefill_with_gqa_share_sparse)):
            source = load_reference(mode)
            reference = getattr(source, "flash_%s_with_gqa_share_sparse" % mode)
            for heads, kv_heads in ((8, 1), (64, 4)):
                with self.subTest(mode=mode, heads=heads, kv_heads=kv_heads):
                    values = inputs(mode, heads, kv_heads)
                    actual = owned(**values)
                    expected = reference(**values)
                    self.assertEqual(actual.dtype, torch.bfloat16)
                    torch.testing.assert_close(actual, expected, atol=.008, rtol=.008)
                    torch.testing.assert_close(actual.float(), dense_reference(values, mode), atol=.06, rtol=.06)
                    torch.cuda.synchronize()
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        captured = owned(**values)
                    for iteration in range(3):
                        for name in ("q", "k_cache", "v_cache"):
                            tensor = values[name]
                            tensor.copy_(torch.randn(tensor.shape, device="cuda", dtype=torch.bfloat16).to(tensor.dtype))
                        if mode == "decode":
                            new_lengths = [127 + iteration, 255 + iteration]
                            values["seq_lens"].copy_(torch.tensor(new_lengths, device="cuda"))
                            for batch, length in enumerate(new_lengths):
                                indices = torch.arange(4, device="cuda", dtype=torch.int32)
                                indices[(length + 127) // 128:] = -1
                                values["topk_idx"][:, batch].copy_(indices)
                        graph.replay()
                        eager = owned(**values)
                        torch.testing.assert_close(captured, eager, atol=0, rtol=0)
                        torch.testing.assert_close(captured.float(), dense_reference(values, mode), atol=.06, rtol=.06)
                    print("M3 %s heads=%d: source parity, FP32 oracle and three changed-input Graph replays passed" %
                          (mode, heads), flush=True)

    def test_masked_oai_channel_quant_3072(self):
        from hcu_sglang.layers.moe.deepep_fp8 import _fused_silu_mul_quant_masked

        config = SimpleNamespace(gemm1_alpha=1.702, gemm1_beta=1.0, gemm1_clamp_limit=7.0,
                                 gate_up_interleaved=False, swiglu_limit=None)
        x = torch.randn(3, 17, 6144, device="cuda", dtype=torch.bfloat16)
        counts = torch.tensor([0, 1, 17], device="cuda", dtype=torch.int32)

        def run():
            valid = torch.arange(17, device="cuda")[None, :] < counts[:, None]
            x.masked_fill_(~valid[:, :, None], float("nan"))
            return _fused_silu_mul_quant_masked(x, counts, config)

        def check(q, scales):
            gate, up = x.float().chunk(2, -1)
            gate = gate.clamp(max=7.0)
            activation = gate * torch.sigmoid(1.702 * gate) * (up.clamp(-7.0, 7.0) + 1)
            scale = activation.abs().amax(-1, keepdim=True).clamp_min(1e-10) / 448.0
            valid = torch.arange(17, device="cuda")[None, :] < counts[:, None]
            torch.testing.assert_close(scales[valid], scale[valid], rtol=3e-5, atol=1e-7)
            expected = (activation / scale).clamp(-448, 448).to(torch.float8_e4m3fn).float() * scale
            torch.testing.assert_close((q.float() * scales)[valid], expected[valid], rtol=.13, atol=.03)
            cosine = torch.nn.functional.cosine_similarity((q.float() * scales)[valid].flatten(),
                                                          activation[valid].flatten(), dim=0)
            self.assertGreaterEqual(float(cosine), .999)

        check(*run())
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            q, scales = run()
        for lengths in ([17, 0, 3], [2, 5, 0], [0, 1, 17]):
            x.copy_(torch.randn_like(x) * 3)
            counts.copy_(torch.tensor(lengths, device="cuda", dtype=torch.int32))
            graph.replay()
            check(q, scales)
        print("M3 masked OAI/3072: empty experts, FP32 oracle and changed-count Graph passed", flush=True)


if __name__ == "__main__":
    unittest.main()
