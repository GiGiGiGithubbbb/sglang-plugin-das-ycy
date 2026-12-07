import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from hcu_sglang.environ import register_envs


register_envs()

from hcu_sglang.layers.attention import minimax_verify_shared as implementation
from hcu_sglang.layers.attention import triton_hcu


class MiniMaxVerifySharedCPUContracts(unittest.TestCase):
    def test_gqa16_geometry_and_split_policy_match_source(self):
        self.assertEqual(implementation.block_config(128, 16), (16, 64, 4))
        self.assertEqual(implementation.block_config(128, 8), (4, 64, 8))
        policy = implementation.VerifyMLA.__new__(implementation.VerifyMLA)
        policy.head_dim = 128
        policy.kv_group_num = 16
        policy.n_head_blocks = 4
        with patch.object(
            implementation, "MINIMAX_GQA16_TARGET_PROGRAMS", 128
        ), patch.object(implementation, "MINIMAX_GQA16_MAX_SPLITS_MIN_BS", 0):
            self.assertEqual(policy._num_splits(1), 32)
            self.assertEqual(policy._num_splits(4), 8)
            self.assertEqual(policy._num_splits(8), 4)

    def test_page64_layout_is_admitted_and_bad_layout_falls_back(self):
        q = torch.empty((4, 64, 128))
        k = torch.empty((4, 4, 128))
        v = torch.empty_like(k)
        key = torch.empty((2, 64, 4, 128), dtype=torch.float8_e4m3fn)
        value = torch.empty_like(key)
        qo = torch.tensor([0, 4], dtype=torch.int32)
        kv = torch.tensor([0, 64], dtype=torch.int32)
        indices = torch.arange(64, dtype=torch.int64)
        args = (q, k, v, key, value, qo, kv, indices, None, True, None, 4)
        with patch.object(implementation, "_kv_layout_hcu_fa", False):
            self.assertTrue(implementation.can_handle(*args, page_size=64))
            self.assertFalse(implementation.can_handle(*args, page_size=32))
        self.assertFalse(
            implementation.verify_shared_kv_fwd(
                q,
                k,
                v,
                torch.empty_like(q),
                key,
                value,
                qo,
                torch.tensor([0, 0], dtype=torch.int32),
                torch.empty(0, dtype=torch.int64),
                None,
                True,
                None,
                4,
                1.0,
                1.0,
                page_size=64,
            )
        )

    def test_page_size_wrapper_and_exact_backend_gate(self):
        baseline = Mock(return_value=False)
        with patch.object(implementation, "verify_shared_kv_fwd", baseline):
            self.assertFalse(triton_hcu._minimax_verify_shared_page64("q"))
        self.assertEqual(baseline.call_args.kwargs["page_size"], 64)

        runner = SimpleNamespace(
            model_config=SimpleNamespace(
                hf_config=SimpleNamespace(
                    architectures=["MiniMaxM3SparseForConditionalGeneration"]
                )
            ),
            kv_cache_dtype=torch.float8_e4m3fn,
        )
        main_pool = SimpleNamespace()
        wrapper_pool = SimpleNamespace(main_pool=main_pool)
        backend = SimpleNamespace(
            use_mla=False,
            topk=1,
            page_size=64,
            dcp_size=1,
            num_head=64,
            num_kv_head=4,
            verify_shared_kv_fwd=baseline,
            use_verify_shared_kv=False,
            token_to_kv_pool=wrapper_pool,
        )
        with patch.dict(
            os.environ,
            {"SGLANG_ENABLE_M3_GFX938_VERIFY_SHARED_KV": "1"},
        ), patch(
            "hcu_sglang.utils.detection.get_gcn_arch", return_value="gfx938:sramecc+"
        ), patch.object(torch.compiler, "disable", side_effect=lambda fn: fn):
            self.assertTrue(triton_hcu._enable_minimax_verify_shared(backend, runner))
        self.assertTrue(backend.use_verify_shared_kv)
        self.assertIs(backend.verify_shared_kv_fwd, triton_hcu._minimax_verify_shared_page64)
        self.assertTrue(main_pool._hcu_m3_scaled_fp8_store)
        self.assertFalse(hasattr(wrapper_pool, "_hcu_m3_scaled_fp8_store"))

    def test_disabled_or_non_minimax_preserves_current_baseline(self):
        baseline = Mock(return_value=False)
        runner = SimpleNamespace(
            model_config=SimpleNamespace(
                hf_config=SimpleNamespace(architectures=["LlamaForCausalLM"])
            ),
            kv_cache_dtype=torch.float8_e4m3fn,
        )
        backend = SimpleNamespace(
            use_mla=False,
            topk=1,
            page_size=64,
            dcp_size=1,
            num_head=64,
            num_kv_head=4,
            verify_shared_kv_fwd=baseline,
            use_verify_shared_kv=False,
            token_to_kv_pool=SimpleNamespace(),
        )
        with patch.dict(
            os.environ,
            {"SGLANG_ENABLE_M3_GFX938_VERIFY_SHARED_KV": "0"},
        ), patch(
            "hcu_sglang.utils.detection.get_gcn_arch", return_value="gfx938"
        ):
            self.assertFalse(triton_hcu._enable_minimax_verify_shared(backend, runner))
        self.assertIs(backend.verify_shared_kv_fwd, baseline)
        self.assertFalse(backend.use_verify_shared_kv)


if __name__ == "__main__":
    unittest.main()
