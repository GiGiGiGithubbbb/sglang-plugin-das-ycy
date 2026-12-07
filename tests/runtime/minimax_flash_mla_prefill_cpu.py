from types import ModuleType
import sys
import unittest
from unittest.mock import Mock, patch

import torch

from hcu_sglang.environ import register_envs
from hcu_sglang.layers.attention import minimax_flash_mla_prefill as module


register_envs()


class MiniMaxFlashMlaPrefillCpuTests(unittest.TestCase):
    def setUp(self):
        module._SCALE_TENSORS.clear()

    def test_page_table_and_main_attention_contract(self):
        q = torch.empty((2, 64, 128), dtype=torch.bfloat16)
        k = torch.empty((256, 4, 128), dtype=torch.bfloat16)
        v = torch.empty_like(k)
        req = torch.arange(256, dtype=torch.int32).reshape(1, -1)
        slots = torch.tensor([0], dtype=torch.int64)
        cu = torch.tensor([0, 2], dtype=torch.int32)
        seq = torch.tensor([130], dtype=torch.int32)
        prefix = torch.tensor([128], dtype=torch.int32)
        topk = torch.zeros((4, 2, 16), dtype=torch.int32)
        indices = torch.empty((2, 4, 16, 128), dtype=torch.int32)
        expected = torch.empty_like(q)
        expand = Mock(return_value=indices)
        sparse = Mock(return_value=(expected, None, None))
        provider = ModuleType("flash_mla")
        provider.flash_mla_sparse_fwd = sparse
        provider.msa128_expand_block_indexes = expand
        module._load_flash_mla.cache_clear()
        with patch.dict(sys.modules, {"flash_mla": provider}):
            output = module.flash_prefill_with_gqa_share_sparse(
                q,
                k,
                v,
                None,
                req,
                slots,
                topk,
                1,
                128,
                cu,
                seq,
                prefix,
                2,
            )
        self.assertIs(output, expected)
        values = expand.call_args.kwargs
        torch.testing.assert_close(
            values["page_table"], torch.tensor([[0, 1]], dtype=torch.int32)
        )
        self.assertEqual(values["s_q_axis"], 0)
        sparse.assert_called_once()

    def test_fp8_cache_quantizes_q_and_passes_native_scales(self):
        q = torch.randn(2, 64, 128, dtype=torch.bfloat16)
        k = torch.randn(256, 4, 128).to(torch.float8_e4m3fn)
        v = torch.randn(256, 4, 128).to(torch.float8_e4m3fn)
        req = torch.arange(256, dtype=torch.int32).reshape(1, -1)
        slots = torch.zeros(1, dtype=torch.int64)
        cu = torch.tensor([0, 2], dtype=torch.int32)
        seq = torch.tensor([256], dtype=torch.int32)
        prefix = torch.tensor([254], dtype=torch.int32)
        topk = torch.zeros((4, 2, 16), dtype=torch.int32)
        indices = torch.empty((2, 4, 16, 128), dtype=torch.int32)
        expected = torch.empty_like(q)
        expand = Mock(return_value=indices)
        sparse = Mock(return_value=(expected, None, None))
        provider = ModuleType("flash_mla")
        provider.flash_mla_sparse_fwd = sparse
        provider.msa128_expand_block_indexes = expand
        module._load_flash_mla.cache_clear()
        from sglang.srt.environ import envs

        with patch.dict(sys.modules, {"flash_mla": provider}), patch.object(
            envs.SGLANG_M3_TRITON_FP8_P_SCALE, "get", return_value=16.0
        ):
            output = module.flash_prefill_with_gqa_share_sparse(
                q,
                k,
                v,
                None,
                req,
                slots,
                topk,
                1,
                128,
                cu,
                seq,
                prefix,
                2,
                q_scale=2.0,
                k_scale=0.5,
                v_scale=0.25,
            )
        self.assertIs(output, expected)
        args = sparse.call_args.args
        values = sparse.call_args.kwargs
        self.assertEqual(args[0].dtype, torch.float8_e4m3fn)
        torch.testing.assert_close(args[0].float(), (q / 2.0).to(torch.float8_e4m3fn).float())
        self.assertEqual(values["sm_scale"], 128**-0.5)
        for name, value in (
            ("q_scale", 2.0),
            ("k_scale", 0.5),
            ("v_scale", 0.25),
            ("p_scale", 16.0),
        ):
            self.assertEqual(values[name].dtype, torch.float32)
            self.assertEqual(values[name].shape, (1,))
            self.assertEqual(values[name].item(), value)

    def test_fp8_cache_requires_calibrated_scales(self):
        values = dict(
            q=torch.randn(1, 64, 128, dtype=torch.bfloat16),
            k_cache=torch.zeros(128, 4, 128, dtype=torch.float8_e4m3fn),
            v_cache=torch.zeros(128, 4, 128, dtype=torch.float8_e4m3fn),
            sink=None,
            req_to_token=torch.arange(128, dtype=torch.int32).reshape(1, -1),
            slot_ids=torch.zeros(1, dtype=torch.int64),
            topk_idx=torch.zeros((4, 1, 16), dtype=torch.int32),
            block_size_q=1,
            block_size_k=128,
            cu_seqlens=torch.tensor([0, 1], dtype=torch.int32),
            seq_lens=torch.tensor([128], dtype=torch.int32),
            prefix_lens=torch.tensor([127], dtype=torch.int32),
            max_seqlen_q=1,
        )
        with self.assertRaisesRegex(ValueError, "calibrated K/V scales"):
            module.flash_prefill_with_gqa_share_sparse(**values)


if __name__ == "__main__":
    unittest.main()
