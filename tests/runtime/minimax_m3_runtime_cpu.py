from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch
from torch import nn

from hcu_sglang.models import minimax_m3_runtime as runtime


class FakeRadixAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.k_scale = nn.Parameter(torch.empty(()), requires_grad=False)
        self.v_scale = nn.Parameter(torch.empty(()), requires_grad=False)
        self.k_scale_float = None
        self.v_scale_float = None


class FakeAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn = FakeRadixAttention()


class FakeLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = FakeAttention()


class FakeMiniMaxModel(nn.Module):
    def __init__(self, layers=2):
        super().__init__()
        self.layers = nn.ModuleList(FakeLayer() for _ in range(layers))
        self.layers_to_capture = []
        self.start_layer = 0
        self.end_layer = layers


class FakeConditionalModel(nn.Module):
    def __init__(self, layers=2):
        super().__init__()
        self.model = FakeMiniMaxModel(layers)
        self.capture_aux_hidden_states = False
        self.config = SimpleNamespace(
            text_config=SimpleNamespace(num_hidden_layers=layers)
        )
        self.pp_group = SimpleNamespace(is_last_rank=True)

    @property
    def start_layer(self):
        return self.model.start_layer

    @property
    def end_layer(self):
        return self.model.end_layer


class MiniMaxM3RuntimeCpuTests(unittest.TestCase):
    @staticmethod
    def _hybrid_backend(dtype):
        pool = SimpleNamespace(
            get_key_buffer=Mock(return_value=torch.empty(1, dtype=dtype))
        )
        return SimpleNamespace(
            sparse_layer_ids=[3, 4],
            sparse=SimpleNamespace(token_to_kv_pool=pool),
        )

    @staticmethod
    def _scaled_layer(layer_id=0):
        return SimpleNamespace(
            layer_id=layer_id,
            k_scale=torch.tensor(0.024),
            v_scale=torch.tensor(0.006),
            k_scale_float=0.024,
            v_scale_float=0.006,
        )

    def test_bf16_minimax_dense_attention_masks_and_restores_scales(self):
        backend = self._hybrid_backend(torch.bfloat16)
        layer = self._scaled_layer()

        def original(actual_backend, q, k, v, actual_layer, *args, **kwargs):
            self.assertIs(actual_backend, backend)
            self.assertTrue(
                all(
                    getattr(actual_layer, name) is None
                    for name in (
                        "k_scale",
                        "v_scale",
                        "k_scale_float",
                        "v_scale_float",
                    )
                )
            )
            return "dense"

        with patch.object(runtime, "is_hcu", return_value=True):
            self.assertEqual(
                runtime.around_minimax_hybrid_attention(
                    original, backend, object(), object(), object(), layer, object()
                ),
                "dense",
            )
        self.assertEqual(layer.k_scale_float, 0.024)
        self.assertEqual(layer.v_scale_float, 0.006)
        self.assertIsInstance(layer.k_scale, torch.Tensor)
        self.assertIsInstance(layer.v_scale, torch.Tensor)

    def test_bf16_minimax_dense_attention_restores_scales_after_error(self):
        backend = self._hybrid_backend(torch.bfloat16)
        layer = self._scaled_layer()

        def original(*args, **kwargs):
            raise RuntimeError("dense failure")

        with patch.object(runtime, "is_hcu", return_value=True):
            with self.assertRaisesRegex(RuntimeError, "dense failure"):
                runtime.around_minimax_hybrid_attention(
                    original, backend, object(), object(), object(), layer, object()
                )
        self.assertEqual(layer.k_scale_float, 0.024)
        self.assertEqual(layer.v_scale_float, 0.006)

    def test_fp8_and_sparse_hybrid_attention_preserve_scales(self):
        original = Mock(return_value="original")
        for backend, layer in (
            (self._hybrid_backend(torch.float8_e4m3fn), self._scaled_layer()),
            (self._hybrid_backend(torch.bfloat16), self._scaled_layer(layer_id=3)),
        ):
            with patch.object(runtime, "is_hcu", return_value=True):
                self.assertEqual(
                    runtime.around_minimax_hybrid_attention(
                        original,
                        backend,
                        object(),
                        object(),
                        object(),
                        layer,
                        object(),
                    ),
                    "original",
                )
            self.assertEqual(layer.k_scale_float, 0.024)
            self.assertEqual(layer.v_scale_float, 0.006)

    def test_non_hcu_hybrid_attention_preserves_effective_original(self):
        backend = SimpleNamespace(sparse_layer_ids=[])
        layer = self._scaled_layer()
        original = Mock(return_value="official")
        with patch.object(runtime, "is_hcu", return_value=False):
            self.assertEqual(
                runtime.around_minimax_hybrid_attention(
                    original,
                    backend,
                    object(),
                    object(),
                    object(),
                    layer,
                    object(),
                ),
                "official",
            )
        original.assert_called_once()

    def test_bf16_sparse_prefill_drops_checkpoint_main_kv_scales(self):
        original = Mock(return_value="prefill")
        k_cache = torch.empty(1, dtype=torch.bfloat16)
        with patch.object(runtime, "is_hcu", return_value=True):
            self.assertEqual(
                runtime.around_minimax_sparse_prefill(
                    original,
                    object(),
                    k_cache,
                    k_scale=0.024,
                    v_scale=0.006,
                    idx_k_scale=0.031,
                    idx_v_scale=0.008,
                ),
                "prefill",
            )
        _, forwarded = original.call_args
        self.assertIsNone(forwarded["k_scale"])
        self.assertIsNone(forwarded["v_scale"])
        self.assertEqual(forwarded["idx_k_scale"], 0.031)
        self.assertEqual(forwarded["idx_v_scale"], 0.008)

    def test_bf16_sparse_decode_drops_positional_main_kv_scales(self):
        original = Mock(return_value="decode")
        args = [object()] * 29
        args[2] = torch.empty(1, dtype=torch.bfloat16)
        args[27] = 0.024
        args[28] = 0.006
        with patch.object(runtime, "is_hcu", return_value=True):
            self.assertEqual(
                runtime.around_minimax_sparse_decode(original, *args), "decode"
            )
        forwarded = original.call_args.args
        self.assertIsNone(forwarded[27])
        self.assertIsNone(forwarded[28])

    def test_fp8_sparse_attention_preserves_checkpoint_main_kv_scales(self):
        original = Mock(return_value="fp8")
        k_cache = torch.empty(1, dtype=torch.float8_e4m3fn)
        with patch.object(runtime, "is_hcu", return_value=True):
            self.assertEqual(
                runtime.around_minimax_sparse_prefill(
                    original,
                    object(),
                    k_cache,
                    k_scale=0.024,
                    v_scale=0.006,
                ),
                "fp8",
            )
        _, forwarded = original.call_args
        self.assertEqual(forwarded["k_scale"], 0.024)
        self.assertEqual(forwarded["v_scale"], 0.006)

    def test_non_hcu_sparse_attention_preserves_original_call(self):
        original = Mock(return_value="official")
        k_cache = torch.empty(1, dtype=torch.bfloat16)
        with patch.object(runtime, "is_hcu", return_value=False):
            self.assertEqual(
                runtime.around_minimax_sparse_prefill(
                    original,
                    object(),
                    k_cache,
                    k_scale=0.024,
                    v_scale=0.006,
                ),
                "official",
            )
        _, forwarded = original.call_args
        self.assertEqual(forwarded["k_scale"], 0.024)
        self.assertEqual(forwarded["v_scale"], 0.006)

    def test_stack1_capture_entry_contract(self):
        model = FakeConditionalModel(layers=60)
        original = Mock()
        with patch.object(runtime, "is_hcu", return_value=True):
            runtime.around_set_eagle3_layers_to_capture(original, model, None)
        original.assert_not_called()
        self.assertEqual(model.model.layers_to_capture, [2, 30, 57])
        self.assertTrue(model.model.layers[2]._is_layer_to_capture)
        self.assertTrue(model.model.layers[30]._is_layer_to_capture)
        self.assertTrue(model.model.layers[57]._is_layer_to_capture)

        model = FakeConditionalModel(layers=60)
        with patch.object(runtime, "is_hcu", return_value=True):
            runtime.around_set_eagle3_layers_to_capture(original, model, [1, 2, 3])
        original.assert_called_once_with(model, [1, 2, 3])

    def test_embedded_kv_scales_load_every_local_layer(self):
        model = FakeConditionalModel()
        weights = []
        expected = []
        for layer_id in range(2):
            for kind, value in (("k", 0.1 + layer_id), ("v", 0.2 + layer_id)):
                name = (
                    f"language_model.model.layers.{layer_id}.self_attn.{kind}_scale"
                )
                weights.append((name, torch.tensor(value)))
                expected.append(value)
        weights.append(("language_model.other", torch.tensor(7.0)))
        consumed = []

        def original(_, stream):
            consumed.extend(name for name, _ in stream)
            return "loaded"

        with patch.object(runtime, "is_hcu", return_value=True):
            self.assertEqual(runtime.around_load_weights(original, model, weights), "loaded")
        self.assertEqual(consumed, ["language_model.other"])
        actual = []
        for layer in model.model.layers:
            actual.extend(
                [
                    layer.self_attn.attn.k_scale.item(),
                    layer.self_attn.attn.v_scale.item(),
                ]
            )
        torch.testing.assert_close(torch.tensor(actual), torch.tensor(expected))
        self.assertTrue(model._hcu_m3_embedded_kv_scales)

    def test_scale_validation_requires_every_materialized_layer(self):
        model = FakeConditionalModel()
        model._hcu_m3_embedded_kv_scales = True
        for index, layer in enumerate(model.model.layers):
            layer.self_attn.attn.k_scale_float = 0.1 + index
            layer.self_attn.attn.v_scale_float = 0.2 + index
        original = Mock(return_value="official")
        with patch.object(runtime, "is_hcu", return_value=True):
            self.assertIsNone(
                runtime.around_load_kv_cache_scales(
                    original, model=model, kv_cache_dtype="fp8_e4m3"
                )
            )
        original.assert_not_called()

        model.model.layers[-1].self_attn.attn.v_scale_float = None
        with patch.object(runtime, "is_hcu", return_value=True):
            with self.assertRaisesRegex(RuntimeError, "1/2"):
                runtime.around_load_kv_cache_scales(
                    original, model=model, kv_cache_dtype="fp8_e4m3"
                )

if __name__ == "__main__":
    unittest.main()
