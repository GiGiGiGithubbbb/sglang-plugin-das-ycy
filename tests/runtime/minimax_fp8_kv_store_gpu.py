import unittest

import torch

from hcu_sglang.layers.attention.minimax_fp8_kv_store import (
    _scaled_fp8_set_kv_buffer,
)
from hcu_sglang.utils.detection import is_hcu


@unittest.skipUnless(torch.cuda.is_available() and is_hcu(), "requires HCU")
class MiniMaxFp8KvStoreGpuTests(unittest.TestCase):
    def test_service_shape_matches_stack1_reference_under_graph_replay(self):
        torch.manual_seed(419)
        rows, heads, dim, slots = 4, 4, 128, 96
        k_scale, v_scale = 0.5, 1.25
        loc = torch.tensor([1, 0, 17, 95], device="cuda", dtype=torch.int64)
        static_k = torch.empty(
            (rows, heads, dim), device="cuda", dtype=torch.bfloat16
        )
        static_v = torch.empty_like(static_k)
        k_cache = torch.zeros(
            (slots, heads, dim), device="cuda", dtype=torch.float8_e4m3fn
        )
        v_cache = torch.zeros_like(k_cache)

        initial_k = torch.randn_like(static_k) * 200
        initial_v = torch.randn_like(static_v) * 500
        static_k.copy_(initial_k)
        static_v.copy_(initial_v)
        _scaled_fp8_set_kv_buffer(
            static_k,
            static_v,
            k_cache,
            v_cache,
            loc,
            k_scale,
            v_scale,
            heads * dim,
            heads * dim,
            slots,
        )

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            _scaled_fp8_set_kv_buffer(
                static_k,
                static_v,
                k_cache,
                v_cache,
                loc,
                k_scale,
                v_scale,
                heads * dim,
                heads * dim,
                slots,
            )

        changed_k = torch.randn_like(static_k) * 200
        changed_v = torch.randn_like(static_v) * 500
        static_k.copy_(changed_k)
        static_v.copy_(changed_v)
        graph.replay()
        fp8_max = torch.finfo(torch.float8_e4m3fn).max
        expected_k = (changed_k.float() / k_scale).clamp(-fp8_max, fp8_max).to(
            torch.float8_e4m3fn
        )
        expected_v = (changed_v.float() / v_scale).clamp(-fp8_max, fp8_max).to(
            torch.float8_e4m3fn
        )
        for row, slot in enumerate(loc.tolist()):
            if slot == 0:
                self.assertEqual(torch.count_nonzero(k_cache[slot]).item(), 0)
                self.assertEqual(torch.count_nonzero(v_cache[slot]).item(), 0)
            else:
                torch.testing.assert_close(k_cache[slot], expected_k[row], rtol=0, atol=0)
                torch.testing.assert_close(v_cache[slot], expected_v[row], rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
