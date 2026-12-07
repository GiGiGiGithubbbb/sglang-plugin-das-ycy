import unittest
from unittest.mock import patch

import torch

from hcu_sglang.environ import register_envs


register_envs()

from hcu_sglang.layers.attention import minimax_verify_shared as implementation
from sglang.kernels.ops.attention.extend_attention import extend_attention_fwd


@unittest.skipIf(not torch.cuda.is_available(), "GPU required")
class MiniMaxVerifySharedGPUContracts(unittest.TestCase):
    def _inputs(self, seed):
        generator = torch.Generator(device="cuda").manual_seed(seed)
        prefix = 4096
        q = torch.randn(
            4, 64, 128, dtype=torch.bfloat16, device="cuda", generator=generator
        )
        k = torch.randn(
            4, 4, 128, dtype=torch.bfloat16, device="cuda", generator=generator
        )
        v = torch.randn(
            4, 4, 128, dtype=torch.bfloat16, device="cuda", generator=generator
        )
        key = torch.randn(
            prefix,
            4,
            128,
            dtype=torch.bfloat16,
            device="cuda",
            generator=generator,
        ).to(torch.float8_e4m3fn)
        value = torch.randn(
            prefix,
            4,
            128,
            dtype=torch.bfloat16,
            device="cuda",
            generator=generator,
        ).to(torch.float8_e4m3fn)
        qo = torch.tensor([0, 4], dtype=torch.int32, device="cuda")
        kv = torch.tensor([0, prefix], dtype=torch.int32, device="cuda")
        indices = torch.arange(prefix, dtype=torch.int64, device="cuda")
        return q, k, v, key, value, qo, kv, indices

    def _reference(self, values):
        q, k, v, key, value, qo, kv, indices = values
        output = torch.empty_like(q)
        extend_attention_fwd(
            q,
            k,
            v,
            output,
            key,
            value,
            qo,
            kv,
            indices,
            None,
            True,
            None,
            4,
            1.0,
            1.0,
            sm_scale=128**-0.5,
            page_size=64,
        )
        return output

    def _actual(self, values, output):
        q, k, v, key, value, qo, kv, indices = values
        ran = implementation.verify_shared_kv_fwd(
            q,
            k,
            v,
            output,
            key,
            value,
            qo,
            kv,
            indices,
            None,
            True,
            None,
            4,
            1.0,
            1.0,
            sm_scale=128**-0.5,
            max_bs=1,
            page_size=64,
        )
        self.assertTrue(ran)

    def test_page64_fp8_gqa16_eager_and_changed_input_graph(self):
        with patch.object(implementation, "_kv_layout_hcu_fa", False):
            values = self._inputs(1)
            output = torch.empty_like(values[0])
            self._actual(values, output)
            torch.cuda.synchronize()
            torch.testing.assert_close(
                output, self._reference(values), atol=8e-2, rtol=2e-2
            )

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                self._actual(values, output)
            graph.replay()
            torch.cuda.synchronize()
            first = output.clone()

            changed = self._inputs(2)
            for current, replacement in zip(values[:5], changed[:5]):
                current.copy_(replacement)
            graph.replay()
            torch.cuda.synchronize()
            self.assertFalse(torch.equal(output, first))
            torch.testing.assert_close(
                output, self._reference(values), atol=8e-2, rtol=2e-2
            )
            policy = next(iter(implementation._VMLA_CACHE.values()))
            self.assertEqual(
                (policy.block_h, policy.block_n, policy.num_warps), (16, 64, 4)
            )


if __name__ == "__main__":
    unittest.main()
