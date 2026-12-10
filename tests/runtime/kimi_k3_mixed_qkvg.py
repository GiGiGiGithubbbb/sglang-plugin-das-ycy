# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

from hcu_sglang.compat.aiter import bootstrap_aiter_compat

bootstrap_aiter_compat()

from hcu_sglang.layers.quantization import slimquant_w4a8_marlin as marlin


class KimiMixedProjectionTests(unittest.TestCase):
    def test_attention_tp_shards_preserve_gate_dtype_and_output_order(self):
        widths = [2, 1, 1, 2]
        in_features = 4
        x = torch.eye(in_features, dtype=torch.bfloat16)
        for rank in (0, 1):
            with self.subTest(rank=rank), patch.object(
                marlin, "get_parallel", return_value=SimpleNamespace(attn_tp_rank=rank)
            ):
                layer = torch.nn.Module()
                layer.parallel_group = "attn_tp"
                layer.output_sizes = [2 * w for w in widths]
                method = marlin.KimiK3MixedQKVGMethod.__new__(marlin.KimiK3MixedQKVGMethod)
                method.create_weights(layer, in_features, widths, in_features, sum(layer.output_sizes), x.dtype)
                expected = []
                for shard, width in enumerate(widths):
                    weight = torch.arange(2 * width * in_features).reshape(2 * width, in_features)
                    if shard == 3:
                        weight = weight.to(x.dtype) + 0.5
                    else:
                        weight = (weight + 4 * shard).to(torch.int8)
                        scale = torch.arange(1, 2 * width + 1, dtype=torch.float32).unsqueeze(1)
                        layer.weight_scale.weight_loader(layer.weight_scale, scale, shard)
                    layer.weight.weight_loader(layer.weight, weight, shard)
                    dequant = weight if shard == 3 else weight.float() * scale
                    expected.append(F.linear(x, dequant.narrow(0, rank * width, width).to(x.dtype)))
                self.assertEqual(layer.weight.dtype, torch.int8)
                self.assertEqual(layer.k3_gate_weight.dtype, x.dtype)
                bias = torch.arange(sum(widths), dtype=x.dtype)
                with patch.object(
                    marlin.SlimQuantW4A8Int8LinearMethod, "apply",
                    side_effect=lambda layer, x, **kw: F.linear(x, (layer.weight * layer.weight_scale).to(x.dtype)),
                ):
                    actual = method.apply(layer, x, bias=bias)
                torch.testing.assert_close(actual, torch.cat(expected, dim=-1) + bias)


if __name__ == "__main__":
    unittest.main()
