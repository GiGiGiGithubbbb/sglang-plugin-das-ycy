import unittest

import torch

from hcu_sglang.layers.quantization.compressed_fp8 import (
    apply_fp8_lightop_channelwise_linear,
)
from hcu_sglang.utils.detection import is_hcu


@unittest.skipUnless(torch.cuda.is_available() and is_hcu(), "requires HCU")
class MiniMaxFusedQkvGpuTests(unittest.TestCase):
    def test_model_shapes_and_graph_replay(self):
        torch.manual_seed(317)
        rows, hidden = 16, 6144
        main_width, index_width = 9216, 640
        x = torch.randn((rows, hidden), device="cuda", dtype=torch.bfloat16)
        weights = [
            torch.randn((width, hidden), device="cuda", dtype=torch.bfloat16)
            for width in (main_width, index_width)
        ]
        scales = [
            weight.abs().float().amax(dim=1, keepdim=True).clamp_min_(1e-12)
            / torch.finfo(torch.float8_e4m3fn).max
            for weight in weights
        ]
        quantized = [
            (weight.float() / scale).to(torch.float8_e4m3fn)
            for weight, scale in zip(weights, scales)
        ]
        fused_weight = torch.cat(quantized, dim=0).contiguous()
        fused_scale = torch.cat(scales, dim=0).contiguous()

        expected = torch.cat(
            [
                apply_fp8_lightop_channelwise_linear(x, weight, scale)
                for weight, scale in zip(quantized, scales)
            ],
            dim=-1,
        )
        actual = apply_fp8_lightop_channelwise_linear(
            x, fused_weight, fused_scale
        )
        torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-3)

        static_x = torch.empty_like(x)
        graph = torch.cuda.CUDAGraph()
        static_x.copy_(x)
        with torch.cuda.graph(graph):
            graph_output = apply_fp8_lightop_channelwise_linear(
                static_x, fused_weight, fused_scale
            )
        changed = torch.randn_like(x)
        static_x.copy_(changed)
        graph.replay()
        changed_expected = torch.cat(
            [
                apply_fp8_lightop_channelwise_linear(changed, weight, scale)
                for weight, scale in zip(quantized, scales)
            ],
            dim=-1,
        )
        torch.testing.assert_close(
            graph_output, changed_expected, rtol=1e-2, atol=1e-3
        )


if __name__ == "__main__":
    unittest.main()
