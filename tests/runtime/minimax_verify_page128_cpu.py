import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from hcu_sglang.environ import register_envs

register_envs()

from hcu_sglang.layers.attention import minimax_verify_shared as implementation
from hcu_sglang.layers.attention import triton_hcu


class MiniMaxVerifyPage128CPUContracts(unittest.TestCase):
    def _fixture(self, page_size):
        baseline = Mock(return_value=False)
        runner = SimpleNamespace(
            model_config=SimpleNamespace(hf_config=SimpleNamespace(
                architectures=["MiniMaxM3SparseForConditionalGeneration"])),
            kv_cache_dtype=torch.float8_e4m3fn,
        )
        backend = SimpleNamespace(
            use_mla=False, topk=1, page_size=page_size, dcp_size=1,
            num_head=64, num_kv_head=4, verify_shared_kv_fwd=baseline,
            use_verify_shared_kv=False, token_to_kv_pool=SimpleNamespace(),
        )
        return backend, runner, baseline

    def _enable(self, backend, runner, enabled="1"):
        with patch.dict(os.environ, {
            "SGLANG_ENABLE_M3_GFX938_VERIFY_SHARED_KV": enabled,
            "SGLANG_ENABLE_SPLITKV_VERIFY": "1",
        }), patch("hcu_sglang.utils.detection.get_gcn_arch", return_value="gfx938"), \
                patch.object(torch.compiler, "disable", side_effect=lambda fn: fn):
            return triton_hcu._enable_minimax_verify_shared(backend, runner)

    def test_bound_page_size_when_upstream_omits_keyword(self):
        for page_size in (64, 128):
            with self.subTest(page_size=page_size):
                backend, runner, _ = self._fixture(page_size)
                self.assertTrue(self._enable(backend, runner))
                with patch.object(implementation, "verify_shared_kv_fwd", return_value=True) as consumer:
                    self.assertTrue(backend.verify_shared_kv_fwd("q"))
                self.assertEqual(consumer.call_args.kwargs["page_size"], page_size)

    def test_page128_uses_actual_official_forward_extend_caller(self):
        backend, runner, _ = self._fixture(128)
        self.assertTrue(self._enable(backend, runner))
        q = torch.randn(4, 64 * 128)
        k = torch.randn(4, 4, 128)
        v = torch.randn_like(k)
        key = torch.empty(3, 128, 4, 128, dtype=torch.float8_e4m3fn)
        value = torch.empty_like(key)
        backend.token_to_kv_pool.get_key_buffer = Mock(return_value=key)
        backend.token_to_kv_pool.get_value_buffer = Mock(return_value=value)
        backend._can_run_dense_fp8_chunked_mha = Mock(return_value=False)
        backend.enable_deterministic = False
        backend.use_verify_splitkv = False
        backend.forward_metadata = SimpleNamespace(
            qo_indptr=torch.tensor([0, 4], dtype=torch.int32),
            kv_indptr=torch.tensor([0, 129], dtype=torch.int32),
            kv_indices=torch.arange(129, dtype=torch.int64),
            custom_mask=None, mask_indptr=None, max_extend_len=4,
        )
        backend.req_to_token_pool = SimpleNamespace(size=2)
        layer = SimpleNamespace(
            qk_head_dim=128, v_head_dim=128, tp_q_head_num=64, layer_id=0,
            logit_capping_method="tanh", logit_cap=0.0,
            is_cross_attention=False,
            attn_type=triton_hcu._upstream.AttentionType.DECODER,
            sliding_window_size=None, k_scale=0.75, v_scale=1.5,
            k_scale_float=0.75, v_scale_float=1.5,
            scaling=128**-0.5, xai_temperature_len=-1,
        )
        output = torch.empty_like(q)
        batch = SimpleNamespace(
            _attn_output=output, mha_one_shot=False,
            forward_mode=SimpleNamespace(is_target_verify=lambda: True),
        )

        def consume(*args, **kwargs):
            self.assertEqual(kwargs["page_size"], 128)
            self.assertIs(args[4], key)
            self.assertIs(args[5], value)
            self.assertIs(args[7], backend.forward_metadata.kv_indptr)
            self.assertIs(args[8], backend.forward_metadata.kv_indices)
            self.assertEqual(args[13:15], (0.75, 1.5))
            args[3].fill_(7)
            return True

        with patch.object(implementation, "verify_shared_kv_fwd", side_effect=consume) as consumer:
            actual = triton_hcu._upstream.TritonAttnBackend.forward_extend(
                backend, q, k, v, layer, batch, save_kv_cache=False)
        consumer.assert_called_once()
        self.assertIs(actual, output)
        self.assertTrue(torch.all(actual == 7))

    def test_unsupported_configuration_preserves_effective_baseline(self):
        cases = [({"page_size": 32}, {}, "1"),
                 ({"topk": 2}, {}, "1"),
                 ({"use_mla": True}, {}, "1"),
                 ({}, {"kv_cache_dtype": torch.bfloat16}, "1"),
                 ({}, {}, "0"),
                 ({}, {"architecture": "LlamaForCausalLM"}, "1")]
        for changes, runner_changes, enabled in cases:
            with self.subTest(changes=changes, runner_changes=runner_changes, enabled=enabled):
                backend, runner, baseline = self._fixture(128)
                for name, value in changes.items():
                    setattr(backend, name, value)
                if "kv_cache_dtype" in runner_changes:
                    runner.kv_cache_dtype = runner_changes["kv_cache_dtype"]
                if "architecture" in runner_changes:
                    runner.model_config.hf_config.architectures = [runner_changes["architecture"]]
                self.assertFalse(self._enable(backend, runner, enabled))
                self.assertIs(backend.verify_shared_kv_fwd, baseline)
                self.assertFalse(backend.use_verify_shared_kv)
                self.assertFalse(hasattr(backend.token_to_kv_pool, "_hcu_m3_scaled_fp8_store"))


if __name__ == "__main__":
    unittest.main()
