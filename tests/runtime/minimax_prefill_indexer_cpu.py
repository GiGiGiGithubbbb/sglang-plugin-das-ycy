import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from hcu_sglang.layers.attention import minimax_prefill_indexer_hooks as module


class PrefillIndexerTests(unittest.TestCase):
    def test_disabled_preserves_current_original(self):
        original = Mock(return_value=object())
        with patch.object(module, "indexer_enabled", return_value=False):
            result = module.around_indexer(original, "input", page_size=64)
        original.assert_called_once_with("input", page_size=64)
        self.assertIs(result, original.return_value)

    def test_short_prompt_does_not_enter_device_or_new_kernel(self):
        q = SimpleNamespace(is_cuda=True, dtype=torch.bfloat16)

        def original(q, max_seqlen_k, block_size_q=1):
            return q

        with patch.object(module, "indexer_enabled", return_value=True), patch.object(
            module, "is_hcu_native_fp8_supported", side_effect=AssertionError("short prompt probed HCU")
        ):
            for length in (1024, 32768, 131071):
                self.assertIs(module.around_indexer(original, q, length), q)

    def test_grouped_query_keeps_original(self):
        q = SimpleNamespace(is_cuda=True, dtype=torch.bfloat16)

        def original(q, max_seqlen_k, block_size_q=2):
            return q

        with patch.object(module, "indexer_enabled", return_value=True):
            self.assertIs(module.around_indexer(original, q, 131072), q)

    def test_cpu_input_never_enters_native_provider(self):
        q = torch.ones(1, 4, 128, dtype=torch.bfloat16)

        def original(q, max_seqlen_k, block_size_q=1):
            return q

        with patch.object(module, "indexer_enabled", return_value=True), patch.object(
            module, "is_hcu_native_fp8_supported", side_effect=AssertionError("CPU probed HCU")
        ):
            self.assertIs(module.around_indexer(original, q, 131072), q)

    def test_long_device_path_preserves_bf16_and_scales(self):
        q = SimpleNamespace(is_cuda=True, dtype=torch.bfloat16, shape=(2048, 4, 128))
        cache = SimpleNamespace(dtype=torch.bfloat16)

        def original(q, k_cache, max_seqlen_k, block_size_q=1, page_size=64, q_scale=1.3, k_scale=.7):
            raise AssertionError("selected long device path used original")

        owned = ModuleType("hcu_sglang.layers.attention.minimax_prefill_indexer")
        owned.flash_prefill_with_topk_index = Mock(return_value=(None, "selected"))
        runtime = ModuleType("sglang.srt.runtime_context")
        runtime.get_spec = lambda: SimpleNamespace(speculative_algorithm=None)
        with patch.object(module, "indexer_enabled", return_value=True), patch.object(
            module, "is_hcu_native_fp8_supported", return_value=True
        ), patch.dict(sys.modules, {owned.__name__: owned, runtime.__name__: runtime}):
            result = module.around_indexer(original, q, cache, 131072)
        self.assertEqual(result, (None, "selected"))
        values = owned.flash_prefill_with_topk_index.call_args.kwargs
        self.assertIs(values["q"], q)
        self.assertIs(values["k_cache"], cache)
        self.assertEqual(values["q_scale"], 1.3)
        self.assertEqual(values["k_scale"], .7)
        self.assertNotIn("page_size", values)


if __name__ == "__main__":
    unittest.main()
