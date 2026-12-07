import unittest

import torch

from hcu_sglang.layers.moe.minimax_router_gemv import minimax_router_gemv
from hcu_sglang.utils.detection import is_hcu


@unittest.skipUnless(torch.cuda.is_available() and is_hcu(), "requires HCU")
class MiniMaxRouterGemvGpuTests(unittest.TestCase):
    def test_numerics_and_graph_replay(self):
        torch.manual_seed(1307)
        weight = torch.randn(
            (128, 6144), device="cuda", dtype=torch.bfloat16
        ).div_(64)
        for rows in (1, 4, 16, 32, 64):
            hidden = torch.randn(
                (rows, 6144), device="cuda", dtype=torch.bfloat16
            ).div_(64)
            actual = minimax_router_gemv(
                hidden, weight, block_k=1024, num_warps=1
            )
            expected = torch.mm(hidden, weight.t(), out_dtype=torch.float32)
            torch.testing.assert_close(actual, expected, rtol=1e-2, atol=3e-4)

        static_hidden = torch.empty_like(hidden)
        graph = torch.cuda.CUDAGraph()
        static_hidden.copy_(hidden)
        with torch.cuda.graph(graph):
            graph_output = minimax_router_gemv(
                static_hidden, weight, block_k=1024, num_warps=1
            )
        changed = torch.randn_like(hidden).div_(32)
        static_hidden.copy_(changed)
        graph.replay()
        expected = torch.mm(changed, weight.t(), out_dtype=torch.float32)
        torch.testing.assert_close(
            graph_output, expected, rtol=1e-2, atol=3e-4
        )


if __name__ == "__main__":
    unittest.main()
