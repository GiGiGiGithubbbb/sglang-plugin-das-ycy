import os
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import Mock, patch

import torch

from hcu_sglang.layers.attention import flashattention_interface as interface
from hcu_sglang.layers.attention import flashattention_backend as backend_hooks


class MiniMaxPrefillCpFlashAttentionCpuTests(unittest.TestCase):
    def test_flattened_cp_query_uses_stack1_varlen_route(self):
        q = torch.empty((7, 64, 128), dtype=torch.bfloat16)
        k = torch.empty((4, 128, 4, 128), dtype=torch.bfloat16)
        v = torch.empty_like(k)
        cu = torch.tensor([0, 3, 7], dtype=torch.int32)
        seq = torch.tensor([9, 11], dtype=torch.int32)
        page_table = torch.zeros((2, 2), dtype=torch.int32)
        expected = torch.empty_like(q)
        varlen = Mock(return_value=expected)
        native = SimpleNamespace(
            flash_attn_varlen_func=varlen,
            flash_attn_with_kvcache=Mock(
                side_effect=AssertionError("decode route must not run")
            ),
            vllm_flash_attn_with_kvcache=Mock(
                side_effect=AssertionError("vLLM decode route must not run")
            ),
        )

        with patch.dict(sys.modules, {"flash_attn": native}), patch.object(
            interface, "is_hcu", return_value=True
        ), patch.object(interface, "_layout_enabled", return_value=False):
            output = interface.flash_attn_with_kvcache(
                q=q,
                k_cache=k,
                v_cache=v,
                cache_seqlens=seq,
                page_table=page_table,
                cu_seqlens_q=cu,
                max_seqlen_q=4,
                softmax_scale=0.125,
                causal=True,
            )

        self.assertIs(output, expected)
        kwargs = varlen.call_args.kwargs
        self.assertIs(kwargs["q"], q)
        self.assertIs(kwargs["cu_seqlens_q"], cu)
        self.assertIs(kwargs["seqused_k"], seq)
        self.assertIs(kwargs["block_table"], page_table)
        self.assertEqual(kwargs["max_seqlen_q"], 4)
        self.assertEqual(kwargs["max_seqlen_k"], 256)
        self.assertEqual(kwargs["layout"], "bshd")

    def test_fp8_varlen_route_supplies_independent_unit_q_descale(self):
        q = torch.empty((4, 64, 128), dtype=torch.float8_e4m3fn)
        k = torch.empty((2, 128, 4, 128), dtype=torch.float8_e4m3fn)
        k_descale = torch.full((1, 4), 0.75, dtype=torch.float32)
        v_descale = torch.full((1, 4), 1.5, dtype=torch.float32)
        expected = torch.empty((4, 64, 128), dtype=torch.bfloat16)
        varlen = Mock(return_value=expected)
        native = SimpleNamespace(
            flash_attn_varlen_func=varlen,
            flash_attn_with_kvcache=Mock(),
            vllm_flash_attn_with_kvcache=Mock(),
        )
        with patch.dict(sys.modules, {"flash_attn": native}), patch.object(
            interface, "is_native_fp8", return_value=True
        ), patch.object(interface, "_layout_enabled", return_value=False):
            output = interface.flash_attn_with_kvcache(
                q=q,
                k_cache=k,
                v_cache=k,
                cache_seqlens=torch.tensor([256], dtype=torch.int32),
                page_table=torch.tensor([[0, 1]], dtype=torch.int32),
                cu_seqlens_q=torch.tensor([0, 4], dtype=torch.int32),
                max_seqlen_q=4,
                causal=True,
                k_descale=k_descale,
                v_descale=v_descale,
            )
        self.assertIs(output, expected)
        values = varlen.call_args.kwargs
        torch.testing.assert_close(values["q_descale"], torch.ones_like(k_descale))
        self.assertNotEqual(
            values["q_descale"].untyped_storage().data_ptr(),
            k_descale.untyped_storage().data_ptr(),
        )

    def test_minimax_fp8_fa_folds_scales_and_restores_layer(self):
        backend = SimpleNamespace(_hcu_m3_calibrated_fp8_kv=True)
        layer = SimpleNamespace(
            layer_id=3,
            scaling=0.125,
            k_scale_float=0.75,
            v_scale_float=1.5,
        )
        expected = torch.ones(2, 4)

        def original(backend, q, k, v, layer, forward_batch, save_kv_cache=True):
            self.assertAlmostEqual(layer.scaling, 0.125 * 0.75)
            return expected

        result = backend_hooks.around_forward_extend(
            original,
            backend,
            torch.empty(1),
            torch.empty(1),
            torch.empty(1),
            layer,
            SimpleNamespace(),
        )
        torch.testing.assert_close(result, expected * 1.5)
        self.assertEqual(layer.scaling, 0.125)


@unittest.skipUnless(
    os.environ.get("HCU_PLUGIN_RUN_GPU_TESTS") == "1",
    "explicit HCU opt-in required",
)
class MiniMaxPrefillCpFlashAttentionGpuTests(unittest.TestCase):
    def test_fp8_scale_fold_matches_dense_oracle(self):
        torch.manual_seed(45)
        rows = 16
        seq_len = 2048
        prefix = seq_len - rows
        k_scale = 0.75
        v_scale = 1.5
        q = torch.randn(
            rows, 64, 128, device="cuda", dtype=torch.bfloat16
        ).to(torch.float8_e4m3fn)
        k = (
            torch.randn(seq_len, 4, 128, device="cuda", dtype=torch.bfloat16)
            / k_scale
        ).to(torch.float8_e4m3fn).view(16, 128, 4, 128)
        v = (
            torch.randn(seq_len, 4, 128, device="cuda", dtype=torch.bfloat16)
            / v_scale
        ).to(torch.float8_e4m3fn).view(16, 128, 4, 128)
        descale_shape = (1, 4)
        with patch.object(interface, "_layout_enabled", return_value=False):
            actual = interface.flash_attn_with_kvcache(
                q=q,
                k_cache=k,
                v_cache=v,
                cache_seqlens=torch.tensor(
                    [seq_len], device="cuda", dtype=torch.int32
                ),
                page_table=torch.arange(
                    16, device="cuda", dtype=torch.int32
                ).reshape(1, -1),
                cu_seqlens_q=torch.tensor(
                    [0, rows], device="cuda", dtype=torch.int32
                ),
                max_seqlen_q=rows,
                softmax_scale=(128**-0.5) * k_scale,
                causal=True,
                k_descale=torch.full(descale_shape, k_scale, device="cuda"),
                v_descale=torch.full(descale_shape, v_scale, device="cuda"),
            )
        actual = actual.float() * v_scale
        k_ref = k.flatten(0, 1).float().repeat_interleave(16, dim=1) * k_scale
        v_ref = v.flatten(0, 1).float().repeat_interleave(16, dim=1) * v_scale
        logits = torch.einsum("qhd,khd->qhk", q.float(), k_ref) * (128**-0.5)
        key_positions = torch.arange(seq_len, device="cuda")
        query_positions = prefix + torch.arange(rows, device="cuda")
        logits.masked_fill_(
            key_positions.reshape(1, -1) > query_positions.reshape(-1, 1, 1),
            float("-inf"),
        )
        expected = torch.einsum("qhk,khd->qhd", logits.softmax(-1), v_ref)
        torch.testing.assert_close(actual, expected, rtol=0.03, atol=0.03)

if __name__ == "__main__":
    unittest.main()
