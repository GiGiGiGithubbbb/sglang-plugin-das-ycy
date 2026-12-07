import os
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from hcu_sglang.environ import register_envs
from hcu_sglang.layers.moe import minimax_router_gemv as kernel
from hcu_sglang.layers.moe import minimax_router_gemv_hooks as hooks


register_envs()


class MiniMaxRouterGemvTests(unittest.TestCase):
    def test_kernel_rejects_unsupported_inputs(self):
        hidden = torch.empty((1, 6144), dtype=torch.bfloat16)
        weight = torch.empty((128, 6144), dtype=torch.bfloat16)
        self.assertFalse(kernel.can_use_minimax_router_gemv(hidden, weight))
        with self.assertRaisesRegex(ValueError, "CUDA/HIP contiguous BF16"):
            kernel.minimax_router_gemv(hidden, weight)

    def test_hook_uses_registered_launch_configuration(self):
        original = Mock()
        layer = SimpleNamespace(
            bf16_router_gemm=True,
            gate=SimpleNamespace(weight=SimpleNamespace(shape=(128, 6144))),
        )
        hidden = SimpleNamespace(shape=(4, 6144))
        selected = object()
        with patch.dict(
            os.environ,
            {
                "SGLANG_OPT_USE_MINIMAX_ROUTER_GEMV": "1",
                "SGLANG_MINIMAX_ROUTER_GEMV_BLOCK_K": "1024",
                "SGLANG_MINIMAX_ROUTER_GEMV_NUM_WARPS": "1",
            },
        ), patch.object(hooks, "is_hcu", return_value=True), patch.object(
            hooks, "can_use_minimax_router_gemv", return_value=True
        ), patch.object(
            hooks, "minimax_router_gemv", return_value=selected
        ) as gemv:
            self.assertIs(
                hooks.around_compute_router_logits(original, layer, hidden),
                selected,
            )
        original.assert_not_called()
        gemv.assert_called_once_with(
            hidden, layer.gate.weight, block_k=1024, num_warps=1
        )

    def test_hook_preserves_current_fallback(self):
        original = Mock(return_value="official")
        layer = SimpleNamespace(
            bf16_router_gemm=True,
            gate=SimpleNamespace(weight=object()),
        )
        with patch.dict(
            os.environ,
            {"SGLANG_OPT_USE_MINIMAX_ROUTER_GEMV": "1"},
        ), patch.object(hooks, "is_hcu", return_value=True), patch.object(
            hooks, "can_use_minimax_router_gemv", return_value=False
        ):
            self.assertEqual(
                hooks.around_compute_router_logits(original, layer, object()),
                "official",
            )
        original.assert_called_once()


if __name__ == "__main__":
    unittest.main()
