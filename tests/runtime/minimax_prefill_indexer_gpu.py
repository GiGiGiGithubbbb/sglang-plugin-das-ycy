import importlib.util
import json
import os
from pathlib import Path
import statistics
import sys
import unittest

import torch

from hcu_sglang.layers.attention import minimax_prefill_indexer as owned
from sglang.kernels.ops.attention.minimax_sparse.prefill import flash_with_topk_idx as upstream


def source_reference():
    path = Path(os.environ["HCU_M3_REFERENCE"]) / "python/sglang/kernels/ops/attention/minimax_sparse/prefill/flash_with_topk_idx.py"
    name = "sglang.kernels.ops.attention.minimax_sparse.prefill.indexer_alignment_reference"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def fixture(prefix, rows, *, monotonic=False):
    length = prefix + rows
    width = ((length + 127) // 128) * 128
    if monotonic:
        bits = (torch.arange(width, device="cuda", dtype=torch.int32) // 128 + 15872).to(torch.int16)
        cache = bits.view(torch.bfloat16)[:, None, None].expand(width, 1, 128).contiguous()
        q = torch.ones(rows, 4, 128, device="cuda", dtype=torch.bfloat16)
    else:
        cache = torch.randn(width, 1, 128, device="cuda", dtype=torch.bfloat16)
        q = torch.randn(rows, 4, 128, device="cuda", dtype=torch.bfloat16)
    return dict(q=q, k_cache=cache, v_cache=None, sink=None,
                req_to_token=torch.arange(width, device="cuda", dtype=torch.int32)[None],
                slot_ids=torch.zeros(1, device="cuda", dtype=torch.int64),
                cu_seqlens=torch.tensor([0, rows], device="cuda", dtype=torch.int32),
                cu_seqblocks_q=torch.tensor([0, rows], device="cuda", dtype=torch.int32),
                seq_lens=torch.tensor([length], device="cuda", dtype=torch.int32),
                prefix_lens=torch.tensor([prefix], device="cuda", dtype=torch.int32),
                max_seqlen_q=rows, max_seqlen_k=length, block_size_q=1, block_size_k=128,
                topk=16, init_blocks=0, local_blocks=1, disable_index_value=True,
                max_seqblock_q=rows, all_seqblock_q=rows, q_scale=1.3, k_scale=.7)


def tuner(module):
    current = module._flash_attn_fwd_with_block_score_kernel
    while not hasattr(current, "cache"):
        current = current.fn
    return current


def timing(function, inputs):
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    start.record()
    for _ in range(10):
        function(**inputs)
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / 10


@unittest.skipUnless(os.environ.get("HCU_PLUGIN_RUN_GPU_TESTS") == "1", "explicit HCU opt-in required")
class LongPrefillIndexerTests(unittest.TestCase):
    def test_source_and_independent_monotonic_topk_oracle(self):
        reference = source_reference()
        values = fixture(131072, 17, monotonic=True)
        for sign in (1, -1):
            values["q"].fill_(sign)
            output, ids = owned.flash_prefill_with_topk_index(**values)
            self.assertIsNone(output)
            _, source_ids = reference.flash_prefill_with_topk_index(**values)
            torch.testing.assert_close(ids, source_ids, rtol=0, atol=0)
            last = 131072 // 128
            want = torch.arange(last - 15, last + 1, device="cuda", dtype=torch.int32) if sign > 0 else torch.cat([
                torch.arange(15, device="cuda", dtype=torch.int32), torch.tensor([last], device="cuda", dtype=torch.int32)])
            torch.testing.assert_close(ids, want[None, None, :].expand_as(ids), rtol=0, atol=0)
        print("Long BF16 indexer: fixed DAS and independent positive/negative top-k oracles passed", flush=True)

    def test_model_warmup_does_not_pin_long_shape_tuning(self):
        torch.manual_seed(42)
        short = fixture(0, 186)
        long = fixture(131072, 2048)
        upstream.flash_prefill_with_topk_index(**short)
        owned.flash_prefill_with_topk_index(**short)
        old_count = len(tuner(upstream).cache)
        new_count = len(tuner(owned).cache)
        upstream.flash_prefill_with_topk_index(**long)
        owned.flash_prefill_with_topk_index(**long)
        self.assertGreater(len(tuner(owned).cache), new_count)
        self.assertEqual(len(tuner(upstream).cache), old_count)
        reference = source_reference()
        _, ids = owned.flash_prefill_with_topk_index(**long)
        _, source_ids = reference.flash_prefill_with_topk_index(**long)
        torch.testing.assert_close(ids, source_ids, rtol=0, atol=0)
        original_times, candidate_times = [], []
        for _ in range(3):
            original_times.append(timing(upstream.flash_prefill_with_topk_index, long))
            candidate_times.append(timing(owned.flash_prefill_with_topk_index, long))
        report = {"original_ms": original_times, "candidate_ms": candidate_times,
                  "candidate_over_original": statistics.median(candidate_times) / statistics.median(original_times),
                  "original_tuning_entries": len(tuner(upstream).cache),
                  "candidate_tuning_entries": len(tuner(owned).cache)}
        print("Long indexer warmup regression: " + json.dumps(report), flush=True)
        self.assertLessEqual(report["candidate_over_original"], .95)


if __name__ == "__main__":
    from hcu_sglang.environ import register_envs
    register_envs()
    unittest.main()
