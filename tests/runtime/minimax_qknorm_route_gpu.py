from types import SimpleNamespace
import unittest

import torch
from torch import nn

from hcu_sglang.models import minimax_m3_fused_qkv as route
from hcu_sglang.utils.detection import is_hcu
from sglang.kernels.ops.attention.minimax_m3_qk_norm_rope import (
    sparse_qk_index_gemma_rmsnorm_rope,
)


@unittest.skipUnless(torch.cuda.is_available() and is_hcu(), "requires HCU")
class MiniMaxQKNormRouteGpuTests(unittest.TestCase):
    def test_service_shape_matches_stack1_kernel_under_graph_replay(self):
        torch.manual_seed(191)
        tokens, head_dim, rotary_dim = 4, 128, 64
        q_heads, kv_heads, index_heads = 64, 4, 16
        device = "cuda"

        def norm():
            return SimpleNamespace(
                variance_epsilon=1e-6,
                weight=nn.Parameter(
                    torch.randn(head_dim, device=device, dtype=torch.float32),
                    requires_grad=False,
                ),
            )

        rotary = SimpleNamespace(
            cos_sin_cache=torch.randn(
                512, rotary_dim, device=device, dtype=torch.bfloat16
            ),
            is_neox_style=True,
        )
        attention = SimpleNamespace(
            q_norm=norm(),
            k_norm=norm(),
            index_q_norm=norm(),
            index_k_norm=norm(),
            rotary_emb=rotary,
            head_dim=head_dim,
            rotary_dim=rotary_dim,
            _can_use_rocm_sparse_qk_index_norm_rope=lambda *args: True,
        )
        shapes = (
            (tokens, q_heads * head_dim),
            (tokens, kv_heads * head_dim),
            (tokens, index_heads * head_dim),
            (tokens, head_dim),
        )
        tensors = [
            torch.randn(shape, device=device, dtype=torch.bfloat16)
            for shape in shapes
        ]
        positions = torch.arange(tokens, device=device, dtype=torch.long)
        original = lambda *args: (_ for _ in ()).throw(
            AssertionError("unexpected official fallback")
        )

        route.around_sparse_qk_index_norm_rope(
            original, attention, positions, *tensors
        )
        static_tensors = [torch.empty_like(tensor) for tensor in tensors]
        for static, tensor in zip(static_tensors, tensors):
            static.copy_(tensor)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            graph_outputs = route.around_sparse_qk_index_norm_rope(
                original, attention, positions, *static_tensors
            )

        changed = [torch.randn_like(tensor) for tensor in tensors]
        for static, tensor in zip(static_tensors, changed):
            static.copy_(tensor)
        graph.replay()
        expected = sparse_qk_index_gemma_rmsnorm_rope(
            *changed,
            attention.q_norm.weight.data,
            attention.k_norm.weight.data,
            attention.index_q_norm.weight.data,
            attention.index_k_norm.weight.data,
            positions,
            rotary.cos_sin_cache,
            attention.q_norm.variance_epsilon,
            head_dim,
            rotary_dim,
            rotary.is_neox_style,
        )
        for actual, reference in zip(graph_outputs, expected):
            torch.testing.assert_close(actual, reference, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
