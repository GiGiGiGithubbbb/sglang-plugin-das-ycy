import os
import unittest
from unittest.mock import patch

import torch

from hcu_sglang.environ import register_envs

register_envs()

from hcu_sglang.layers.attention import minimax_verify_shared as implementation


@unittest.skipUnless(os.getenv("HCU_PLUGIN_RUN_GPU_TESTS") == "1" and torch.cuda.is_available(), "explicit GPU opt-in required")
class MiniMaxVerifyPage128GPUContracts(unittest.TestCase):
    def _inputs(self, seed, changed=False):
        generator = torch.Generator(device="cuda").manual_seed(seed)

        def random(*shape):
            return torch.randn(*shape, dtype=torch.bfloat16, device="cuda", generator=generator)

        q, k, v = random(8, 64, 128), random(8, 4, 128), random(8, 4, 128)
        key = random(6, 128, 4, 128).to(torch.float8_e4m3fn)
        value = random(6, 128, 4, 128).to(torch.float8_e4m3fn)
        lengths = (129, 127) if changed else (127, 129)
        pages = ((2, 5), (1, 0)) if changed else ((4, 1), (3, 0))
        indices = [page_ids[t // 128] * 128 + t % 128
                   for length, page_ids in zip(lengths, pages) for t in range(length)]
        qo = torch.tensor([0, 4, 8], dtype=torch.int32, device="cuda")
        kv = torch.tensor([0, lengths[0], sum(lengths)], dtype=torch.int32, device="cuda")
        indices = torch.tensor(indices, dtype=torch.int64, device="cuda")
        return q, k, v, key, value, qo, kv, indices

    def _reference(self, values):
        q, k, v, key, value, qo, kv, indices = values
        key, value = key.flatten(0, 1).float() * 0.75, value.flatten(0, 1).float() * 1.5
        qo, kv = qo.tolist(), kv.tolist()
        output = torch.empty_like(q)
        for batch in range(2):
            prefix_indices = indices[kv[batch]:kv[batch + 1]]
            prefix_k, prefix_v = key[prefix_indices], value[prefix_indices]
            for row in range(qo[batch], qo[batch + 1]):
                full_k = torch.cat((prefix_k, k[qo[batch]:row + 1].float())).repeat_interleave(16, dim=1)
                full_v = torch.cat((prefix_v, v[qo[batch]:row + 1].float())).repeat_interleave(16, dim=1)
                scores = torch.einsum("hd,thd->ht", q[row].float(), full_k) * 128**-0.5
                output[row] = torch.einsum("ht,thd->hd", scores.softmax(-1), full_v)
        return output

    def _actual(self, values, output):
        q, k, v, key, value, qo, kv, indices = values
        self.assertTrue(implementation.verify_shared_kv_fwd(
            q, k, v, output, key, value, qo, kv, indices,
            None, True, None, 4, 0.75, 1.5,
            sm_scale=128**-0.5, max_bs=2, page_size=128))

    def test_page128_physical_pages_scales_and_changed_metadata_graph(self):
        with patch.object(implementation, "_kv_layout_hcu_fa", False):
            values = self._inputs(128)
            output = torch.empty_like(values[0])
            self._actual(values, output)
            torch.cuda.synchronize()
            torch.testing.assert_close(output, self._reference(values), atol=8e-2, rtol=2e-2)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                self._actual(values, output)
            graph.replay()
            torch.cuda.synchronize()
            first = output.clone()
            changed = self._inputs(129, changed=True)
            for current, replacement in zip(values, changed):
                current.copy_(replacement)
            graph.replay()
            torch.cuda.synchronize()
            self.assertFalse(torch.equal(first, output))
            torch.testing.assert_close(output, self._reference(values), atol=8e-2, rtol=2e-2)


if __name__ == "__main__":
    unittest.main()
