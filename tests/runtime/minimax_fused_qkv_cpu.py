import os
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch
from torch import nn

from hcu_sglang.environ import register_envs
from hcu_sglang.models import minimax_m3_fused_qkv as fused


register_envs()


class FakeQuantMethod:
    def apply(self, layer, x, bias):
        return layer.weight, layer.weight_scale, layer.scheme


class FakeProjection(nn.Module):
    def __init__(self, weight, scale, scheme, quant_method):
        super().__init__()
        self.weight = nn.Parameter(weight, requires_grad=False)
        self.weight_scale = nn.Parameter(scale, requires_grad=False)
        self.scheme = scheme
        self.quant_method = quant_method
        self.input_scale = None
        self.input_size = weight.shape[1]
        self.input_size_per_partition = weight.shape[1]
        self.output_size_per_partition = weight.shape[0]
        self.params_dtype = torch.bfloat16
        self.orig_dtype = torch.bfloat16


class FakeAttention(nn.Module):
    def __init__(self, *, static=False):
        super().__init__()
        scheme = SimpleNamespace(
            strategy="channel", is_static_input_scheme=static
        )
        method = FakeQuantMethod()
        self.qkv_proj = FakeProjection(
            torch.arange(12, dtype=torch.float32).reshape(3, 4),
            torch.tensor([[1.0], [2.0], [3.0]]),
            scheme,
            method,
        )
        self.index_qkv_proj = FakeProjection(
            torch.arange(8, dtype=torch.float32).reshape(2, 4) + 20,
            torch.tensor([[4.0], [5.0]]),
            scheme,
            method,
        )
        self._fuse_qkv_index_enabled = True
        self._fused_qkv_index = None


class MiniMaxFusedQkvTests(unittest.TestCase):
    @staticmethod
    def _attention_for_qknorm_route():
        rotary = SimpleNamespace(
            cos_sin_cache=torch.empty((8, 64)),
            rotary_dim=64,
            is_neox_style=True,
        )
        norm = lambda: SimpleNamespace(
            variance_epsilon=1e-6,
            weight=nn.Parameter(torch.ones(128), requires_grad=False),
        )
        return SimpleNamespace(
            qk_norm_type="per_head",
            use_gemma_norm=True,
            q_norm=norm(),
            k_norm=norm(),
            index_q_norm=norm(),
            index_k_norm=norm(),
            rotary_emb=rotary,
            index_rotary_emb=rotary,
            rotary_dim=64,
            head_dim=128,
            idx_head_dim=128,
            is_sparse_attention_layer=True,
            _use_fused_qknorm_rope=True,
            _combined_qknorm_ok=True,
        )

    def test_hcu_restores_stack1_rocm_qknorm_route(self):
        attention = self._attention_for_qknorm_route()
        marker = object()
        with patch.object(fused, "is_hcu", return_value=True):
            self.assertIs(fused.after_attention_init(marker, attention), marker)
        self.assertFalse(attention._use_fused_qknorm_rope)
        self.assertFalse(attention._combined_qknorm_ok)
        self.assertTrue(attention._can_use_rocm_qk_norm_rope_static)
        self.assertTrue(attention._can_use_rocm_index_qk_norm_rope_static)
        self.assertTrue(attention._can_use_rocm_sparse_qk_index_norm_rope_static)

    def test_non_hcu_preserves_official_qknorm_route(self):
        attention = self._attention_for_qknorm_route()
        with patch.object(fused, "is_hcu", return_value=False):
            fused.after_attention_init(None, attention)
        self.assertTrue(attention._use_fused_qknorm_rope)
        self.assertTrue(attention._combined_qknorm_ok)

    def test_prefill_cp_uses_stack1_non_cache_qknorm_route(self):
        attention = SimpleNamespace(
            _sparse_qk_index_norm_rope=Mock(return_value="cp")
        )
        original = Mock(return_value="official")
        tensors = [torch.empty(1) for _ in range(6)]
        batch = SimpleNamespace(attn_cp_metadata=object())
        with patch.object(fused, "is_hcu", return_value=True), patch(
            "sglang.srt.runtime_context.get_parallel",
            return_value=SimpleNamespace(dcp_enabled=False),
        ):
            self.assertEqual(
                fused.around_sparse_qk_index_norm_rope_cache(
                    original,
                    attention,
                    *tensors,
                    None,
                    batch,
                ),
                "cp",
            )
        original.assert_not_called()
        attention._sparse_qk_index_norm_rope.assert_called_once_with(
            tensors[0], tensors[1], tensors[2], tensors[4], tensors[5]
        )

    def test_non_cp_cache_qknorm_preserves_effective_original(self):
        attention = SimpleNamespace()
        original = Mock(return_value="official")
        tensors = [torch.empty(1) for _ in range(6)]
        batch = SimpleNamespace(attn_cp_metadata=None)
        with patch.object(fused, "is_hcu", return_value=True), patch(
            "sglang.srt.runtime_context.get_parallel",
            return_value=SimpleNamespace(dcp_enabled=False),
        ):
            self.assertEqual(
                fused.around_sparse_qk_index_norm_rope_cache(
                    original, attention, *tensors, None, batch
                ),
                "official",
            )
        original.assert_called_once_with(attention, *tensors, None, batch)

    def test_qknorm_wrappers_use_rocm_kernels_and_preserve_fallback(self):
        attention = self._attention_for_qknorm_route()
        positions = torch.tensor([1])
        q = torch.empty((1, 128))
        k = torch.empty((1, 128))
        idx_q = torch.empty((1, 128))
        idx_k = torch.empty((1, 128))
        attention._can_use_rocm_qk_norm_rope = Mock(return_value=True)
        attention._can_use_rocm_sparse_qk_index_norm_rope = Mock(return_value=True)
        original = Mock(return_value="fallback")
        qk_result = (object(), object())
        sparse_result = (object(), object(), object(), object())
        with patch.object(fused, "is_hcu", return_value=True), patch(
            "sglang.kernels.ops.attention.minimax_m3_qk_norm_rope.qk_gemma_rmsnorm_rope",
            return_value=qk_result,
        ) as qk_kernel, patch(
            "sglang.kernels.ops.attention.minimax_m3_qk_norm_rope.sparse_qk_index_gemma_rmsnorm_rope",
            return_value=sparse_result,
        ) as sparse_kernel:
            self.assertIs(
                fused.around_qk_norm_rope(original, attention, positions, q, k),
                qk_result,
            )
            self.assertIs(
                fused.around_sparse_qk_index_norm_rope(
                    original, attention, positions, q, k, idx_q, idx_k
                ),
                sparse_result,
            )
        qk_kernel.assert_called_once()
        sparse_kernel.assert_called_once()
        original.assert_not_called()

        with patch.object(fused, "is_hcu", return_value=False):
            self.assertEqual(
                fused.around_qk_norm_rope(original, attention, positions, q, k),
                "fallback",
            )
        original.assert_called_once_with(attention, positions, q, k)

    def test_dynamic_channel_weights_and_scales_are_fused(self):
        attention = FakeAttention()
        original = Mock(return_value=None)
        with patch.dict(
            os.environ,
            {
                "SGLANG_USE_LIGHTOP_CHANNEL_FP8": "1",
                "SGLANG_OPT_USE_MINIMAX_FUSED_CHANNEL_FP8_QKV_INDEX": "1",
            },
        ), patch.object(fused, "is_hcu", return_value=True):
            self.assertTrue(
                fused.around_maybe_build_fused_qkv_index(original, attention)
            )
        original.assert_called_once_with(attention)
        holder = attention._fused_qkv_index
        self.assertEqual(tuple(holder.weight.shape), (5, 4))
        self.assertEqual(holder.weight_scale[:, 0].tolist(), [1, 2, 3, 4, 5])
        self.assertIs(holder.scheme, attention.qkv_proj.scheme)
        self.assertEqual(attention.qkv_proj.weight.numel(), 0)
        self.assertEqual(attention.index_qkv_proj.weight_scale.numel(), 0)
        self.assertIsNone(attention.qkv_proj.quant_method)
        weight, scale, scheme = holder(torch.ones(1, 4))
        self.assertIs(weight, holder.weight)
        self.assertIs(scale, holder.weight_scale)
        self.assertIs(scheme, holder.scheme)

    def test_static_channel_preserves_current_original(self):
        attention = FakeAttention(static=True)
        original = Mock(return_value="official")
        with patch.dict(
            os.environ,
            {"SGLANG_USE_LIGHTOP_CHANNEL_FP8": "1"},
        ), patch.object(fused, "is_hcu", return_value=True):
            self.assertEqual(
                fused.around_maybe_build_fused_qkv_index(original, attention),
                "official",
            )
        self.assertIsNone(attention._fused_qkv_index)

    def test_decoder_enables_stack1_lightop_norm_quant_contract(self):
        layer = SimpleNamespace(self_attn=FakeAttention())
        marker = object()
        with patch.dict(
            os.environ,
            {
                "SGLANG_USE_LIGHTOP_CHANNEL_FP8": "1",
                "SGLANG_USE_LIGHTOP_GEMMA_RMSNORM": "1",
                "SGLANG_OPT_USE_MINIMAX_LIGHTOP_GEMMA_RMSNORM_FP8_QUANT": "1",
            },
        ), patch.object(fused, "is_hcu", return_value=True):
            self.assertIs(fused.after_decoder_init(marker, layer), marker)
        self.assertTrue(layer.use_lightop_gemma_rmsnorm_fp8_quant)

    def test_decoder_passes_lightop_quant_format_to_official_boundary(self):
        layer = SimpleNamespace(use_lightop_gemma_rmsnorm_fp8_quant=True)
        original = Mock(return_value="official")
        captured = object()
        with patch.object(fused, "is_hcu", return_value=True):
            self.assertEqual(
                fused.around_decoder_forward(
                    original,
                    layer,
                    "positions",
                    "hidden",
                    "batch",
                    captured,
                ),
                "official",
            )
        original.assert_called_once_with(
            layer,
            "positions",
            "hidden",
            "batch",
            captured_last_layer_outputs=captured,
            quant_format="lightop_fp8_per_token",
        )

    def test_lightop_norm_quant_preserves_stack1_residual_contract(self):
        norm = SimpleNamespace(forward_with_lightop_fp8_quant=Mock())
        hidden = torch.randn(2, 4)
        quantized = (torch.empty(2, 4), torch.empty(2, 1))
        norm.forward_with_lightop_fp8_quant.return_value = quantized

        output, residual = fused._update_and_read_residual_lightop_fp8_per_token(
            norm, hidden, None, None
        )
        self.assertIs(output, quantized)
        self.assertIs(residual, hidden)
        norm.forward_with_lightop_fp8_quant.assert_called_once_with(hidden)

        residual_in = torch.randn(2, 4)
        residual_out = torch.randn(2, 4)
        post = torch.randn(2, 4)
        norm.forward_with_lightop_fp8_quant.reset_mock(
            return_value=True
        )
        norm.forward_with_lightop_fp8_quant.return_value = (
            quantized,
            residual_out,
        )
        result = fused._update_and_read_residual_lightop_fp8_per_token(
            norm, hidden, residual_in, post
        )
        self.assertIs(result[0], quantized)
        self.assertIs(result[1], residual_out)
        norm.forward_with_lightop_fp8_quant.assert_called_once_with(
            hidden, residual_in, post
        )

    def test_lightop_norm_quant_dispatch_preserves_fallback(self):
        original = Mock(return_value="plain")
        with patch.dict(
            os.environ,
            {
                "SGLANG_USE_LIGHTOP_CHANNEL_FP8": "1",
                "SGLANG_USE_LIGHTOP_GEMMA_RMSNORM": "1",
                "SGLANG_OPT_USE_MINIMAX_LIGHTOP_GEMMA_RMSNORM_FP8_QUANT": "1",
            },
        ), patch.object(fused, "is_hcu", return_value=True):
            self.assertIs(
                fused.around_norm_quant_kernel(
                    original, "lightop_fp8_per_token"
                ),
                fused._update_and_read_residual_lightop_fp8_per_token,
            )
            self.assertEqual(fused.around_norm_quant_kernel(original, ""), "plain")
        original.assert_called_once_with("")


if __name__ == "__main__":
    unittest.main()
