import os
import unittest

import torch

from minimax_cp_draft_cpu import MiniMaxCPDraftTests
from hcu_sglang.speculative_minimax_cp import around_draft_init
from sglang.srt.mem_cache.memory_pool import _set_kv_buffer_impl


@unittest.skipUnless(os.environ.get("HCU_PLUGIN_RUN_GPU_TESTS") == "1", "explicit HCU opt-in required")
class MiniMaxCPDraftKVTests(unittest.TestCase):
    def test_cp_draft_full_head_kv_store_and_dynamic_graph_replay(self):
        harness = MiniMaxCPDraftTests()
        harness.setUp()
        self.addCleanup(harness.doCleanups)
        worker = harness.construct(around_draft_init)
        self.assertTrue(worker.draft_owns_attention)
        self.assertEqual(worker.draft_runner.kv_heads, 64)
        keys = torch.randn(4, worker.draft_runner.kv_heads, 128, dtype=torch.bfloat16, device="cuda")
        values = torch.randn_like(keys)
        key_cache = torch.zeros(16, 64, 128, dtype=keys.dtype, device=keys.device)
        value_cache = torch.zeros_like(key_cache)
        indices = torch.arange(1, 5, device="cuda", dtype=torch.int64)

        def write():
            _set_kv_buffer_impl(keys, values, key_cache, value_cache, indices,
                                64 * 128, keys.dtype, torch.cuda, 16)

        write()
        torch.cuda.synchronize()
        torch.testing.assert_close(key_cache[indices], keys, rtol=0, atol=0)
        torch.testing.assert_close(value_cache[indices], values, rtol=0, atol=0)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            write()
        for offset, scale in ((5, 0.5), (9, 1.75)):
            keys.copy_(torch.randn_like(keys) * scale)
            values.copy_(torch.randn_like(values) * scale)
            indices.copy_(torch.arange(offset, offset + 4, device=keys.device))
            graph.replay()
            torch.cuda.synchronize()
            torch.testing.assert_close(key_cache[indices], keys, rtol=0, atol=0)
            torch.testing.assert_close(value_cache[indices], values, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
