import unittest
from unittest.mock import Mock, patch
import sys
from types import ModuleType, SimpleNamespace

import torch

from hcu_sglang.layers.attention import minimax_fp8 as module


class MinimaxFp8Tests(unittest.TestCase):
    def test_disabled_preserves_arguments_and_result(self):
        original = Mock(return_value=object())
        token = object()
        with patch.object(module, "enabled", return_value=False):
            result = module.around_prefill(original, token, loc_mapping="unchanged")
        original.assert_called_once_with(token, loc_mapping="unchanged")
        self.assertIs(result, original.return_value)

    def test_bf16_flash_mla_prefill_uses_existing_hook(self):
        q = SimpleNamespace(is_cuda=True, dtype=torch.bfloat16, shape=(2, 64, 128))
        cache = SimpleNamespace(dtype=torch.bfloat16)
        owned = ModuleType(
            "hcu_sglang.layers.attention.minimax_flash_mla_prefill"
        )
        owned.flash_prefill_with_gqa_share_sparse = Mock(return_value="flashmla")

        def original(q, k_cache, v_cache, loc_mapping=None):
            raise AssertionError("selected FlashMLA path delegated")

        with patch.object(module, "flash_mla_prefill_enabled", return_value=True), patch.object(
            module, "get_gcn_arch", return_value="gfx938"
        ), patch.dict(sys.modules, {owned.__name__: owned}):
            result = module.around_prefill(original, q, cache, cache)
        self.assertEqual(result, "flashmla")
        values = owned.flash_prefill_with_gqa_share_sparse.call_args.kwargs
        self.assertIs(values["q"], q)
        self.assertIs(values["k_cache"], cache)

    def test_cpu_input_keeps_effective_original(self):
        q = torch.randn(2, 8, 128)

        def original(q, *, q_scale, loc_mapping):
            self.assertEqual(q_scale, 2.5)
            self.assertEqual(loc_mapping, "cpu-map")
            return q

        with patch.object(module, "enabled", return_value=True), patch.object(
            module, "is_hcu_native_fp8_supported", side_effect=AssertionError("CPU probed HCU")
        ):
            result = module.around_prefill(original, q, q_scale=2.5, loc_mapping="cpu-map")
        self.assertIs(result, q)

    def test_query_scale_is_applied_once_before_fp8_cast(self):
        q = torch.tensor([0.25, 1.0, -3.0, 12.0], dtype=torch.bfloat16)
        result = module.quantize_q(q, 2.0)
        self.assertEqual(result.dtype, torch.float8_e4m3fn)
        torch.testing.assert_close(result.float(), (q / 2.0).to(torch.float8_e4m3fn).float(), rtol=0, atol=0)
        self.assertIs(module.quantize_q(result, 2.0), result)

    def test_unit_scale_and_default_match(self):
        q = torch.randn(4, 16, dtype=torch.bfloat16)
        torch.testing.assert_close(module.quantize_q(q, None).float(),
                                   module.quantize_q(q, 1.0).float(), rtol=0, atol=0)

    def test_disabled_backend_does_not_mutate_state(self):
        backend = object()
        sentinel = object()
        with patch.object(module, "enabled", return_value=False):
            self.assertIs(module.after_backend_init(sentinel, backend, object()), sentinel)

    def test_hcu_backend_restores_rocm_speculative_capability(self):
        backend = SimpleNamespace(
            kv_pool=SimpleNamespace(
                main_pool=SimpleNamespace(dtype=torch.float8_e4m3fn),
                index_k_pool=SimpleNamespace(dtype=torch.bfloat16),
            ),
            fp8_attn_gemm=False,
            use_dense_sparse_decode=False,
            hisparse_coordinator=None,
            is_hip=False,
        )
        runner = SimpleNamespace(
            server_args=object(),
            dtype=torch.bfloat16,
        )
        config = SimpleNamespace(
            attention_backend="triton", kv_cache_dtype="fp8_e4m3", attn_cp_size=1
        )
        with patch.object(module, "enabled", return_value=True), patch.object(
            module, "get_gcn_arch", return_value="gfx938"
        ), patch(
            "sglang.srt.arg_groups.overrides.resolving_view", return_value=config
        ):
            module.after_backend_init(None, backend, runner)
        self.assertTrue(backend.is_hip)
        self.assertTrue(backend.triton_fp8_main_attn_gemm)

    def test_decode_adapter_preserves_scales_and_ignores_only_page_hint(self):
        q = SimpleNamespace(is_cuda=True, shape=(2, 64, 128))
        cache = torch.empty(1, 4, 128, dtype=torch.float8_e4m3fn)
        q8 = torch.empty(2, 64, 128, dtype=torch.float8_e4m3fn)
        calls = []

        def original(q, sink, k_cache, v_cache, *, q_scale, k_scale, v_scale,
                     page_size=0, hisparse_slots=None):
            raise AssertionError("Supported device path called original")

        def implementation(**values):
            calls.append(values)
            return cache

        fake = ModuleType("hcu_sglang.layers.attention.minimax_fp8_decode")
        fake.flash_decode_with_gqa_share_sparse = implementation
        with patch.object(module, "enabled", return_value=True), patch.object(
            module, "is_hcu_native_fp8_supported", return_value=True
        ), patch.object(module, "quantize_q", return_value=q8) as quant, patch.dict(
            sys.modules, {fake.__name__: fake}
        ):
            result = module.around_decode(original, q, None, cache, cache,
                       q_scale=1.3, k_scale=.7, v_scale=2.0, page_size=64)
        self.assertIs(result, cache)
        quant.assert_called_once_with(q, 1.3)
        self.assertIs(calls[0]["q"], q8)
        self.assertEqual(calls[0]["q_scale"], 1.3)
        self.assertEqual(calls[0]["k_scale"], .7)
        self.assertEqual(calls[0]["v_scale"], 2.0)
        self.assertNotIn("page_size", calls[0])
        self.assertNotIn("hisparse_slots", calls[0])

    def test_hisparse_fails_before_executing_source_kernel(self):
        q = SimpleNamespace(is_cuda=True, shape=(2, 64, 128))
        cache = torch.empty(1, 4, 128, dtype=torch.float8_e4m3fn)

        def original(q, k_cache, v_cache, loc_mapping=None):
            raise AssertionError("Unsupported path silently fell back")

        with patch.object(module, "enabled", return_value=True), patch.object(
            module, "is_hcu_native_fp8_supported", return_value=True
        ):
            with self.assertRaises(NotImplementedError):
                module.around_prefill(original, q, cache, cache, loc_mapping=object())


if __name__ == "__main__":
    unittest.main()
