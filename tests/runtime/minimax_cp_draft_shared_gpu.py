import os
import unittest

import torch

from minimax_cp_draft_shared_cpu import MiniMaxCPDraftSharedTests
from hcu_sglang.speculative_minimax_cp import around_resolve_shared_embed_and_head


@unittest.skipUnless(os.environ.get("HCU_PLUGIN_RUN_GPU_TESTS") == "1", "explicit HCU opt-in required")
class MiniMaxCPDraftSharedGPU(unittest.TestCase):
    def test_replicated_embedding_and_head_dynamic_graph_replay(self):
        harness = MiniMaxCPDraftSharedTests()
        harness.setUp()
        self.addCleanup(harness.doCleanups)
        harness.full_embed = harness.full_embed.to(device="cuda", dtype=torch.bfloat16)
        harness.full_head = harness.full_head.to(device="cuda", dtype=torch.bfloat16)
        harness.target_embed.to(device="cuda", dtype=torch.bfloat16)
        harness.target_head.to(device="cuda", dtype=torch.bfloat16)
        harness.model.to(device="cuda", dtype=torch.bfloat16)
        embed, head = harness.resolve(around_resolve_shared_embed_and_head)
        harness.model.set_embed_and_head(embed, head)
        ids = torch.tensor([0, 17, 63, 127], device="cuda")

        def forward():
            hidden = harness.model.model.embed_tokens(ids)
            logits = torch.nn.functional.linear(hidden, harness.model.lm_head.weight)
            return hidden, logits

        hidden, logits = forward()
        torch.cuda.synchronize()
        torch.testing.assert_close(hidden, harness.full_embed[ids], rtol=0, atol=0)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            hidden, logits = forward()
        for values in ([127, 64, 31, 0], [19, 112, 47, 80]):
            ids.copy_(torch.tensor(values, device="cuda"))
            graph.replay()
            torch.cuda.synchronize()
            expected_hidden = harness.full_embed[ids]
            expected_logits = expected_hidden.float() @ harness.full_head.float().T
            torch.testing.assert_close(hidden, expected_hidden, rtol=0, atol=0)
            torch.testing.assert_close(logits, expected_logits.to(logits.dtype), rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
