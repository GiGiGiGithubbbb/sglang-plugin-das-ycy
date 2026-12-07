import os
import unittest
from unittest.mock import patch

import torch
import triton

from hcu_sglang.environ import register_envs
from hcu_sglang.layers.attention import minimax_flash_mla_prefill as owned
from hcu_sglang.layers.attention import minimax_fp8_prefill
from sglang.kernels.ops.attention.minimax_sparse.prefill.topk_sparse import (
    flash_prefill_with_gqa_share_sparse as reference,
)
from sglang.kernels.ops.attention.minimax_sparse.prefill import topk_sparse


register_envs()


def fixture():
    prefix = 2032
    rows = 16
    length = prefix + rows
    q = torch.randn(rows, 64, 128, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(length, 4, 128, device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    topk = torch.arange(16, device="cuda", dtype=torch.int32)
    return dict(
        q=q,
        k_cache=k,
        v_cache=v,
        sink=None,
        req_to_token=torch.arange(
            length, device="cuda", dtype=torch.int32
        ).reshape(1, -1),
        slot_ids=torch.zeros(1, device="cuda", dtype=torch.int64),
        topk_idx=topk.reshape(1, 1, 16).expand(4, rows, 16).contiguous(),
        block_size_q=1,
        block_size_k=128,
        cu_seqlens=torch.tensor([0, rows], device="cuda", dtype=torch.int32),
        seq_lens=torch.tensor([length], device="cuda", dtype=torch.int32),
        prefix_lens=torch.tensor([prefix], device="cuda", dtype=torch.int32),
        max_seqlen_q=rows,
    )


def dense_reference(values):
    q = values["q"].float()
    k = values["k_cache"].float().repeat_interleave(16, dim=1)
    v = values["v_cache"].float().repeat_interleave(16, dim=1)
    logits = torch.einsum("qhd,khd->qhk", q, k) * (128**-0.5)
    key_positions = torch.arange(k.shape[0], device="cuda")
    query_positions = values["prefix_lens"][0] + torch.arange(
        q.shape[0], device="cuda"
    )
    logits.masked_fill_(
        key_positions.reshape(1, -1) > query_positions.reshape(-1, 1, 1),
        float("-inf"),
    )
    return torch.einsum("qhk,khd->qhd", logits.softmax(-1), v)


def fp8_fixture():
    values = fixture()
    values["q_scale"] = 1.25
    values["k_scale"] = 0.75
    values["v_scale"] = 1.5
    values["k_cache"] = (values["k_cache"] / values["k_scale"]).to(
        torch.float8_e4m3fn
    )
    values["v_cache"] = (values["v_cache"] / values["v_scale"]).to(
        torch.float8_e4m3fn
    )
    return values


def fp8_dense_reference(values):
    q = (values["q"] / values["q_scale"]).to(torch.float8_e4m3fn).float()
    q = q * values["q_scale"]
    k = values["k_cache"].float() * values["k_scale"]
    v = values["v_cache"].float() * values["v_scale"]
    k = k.repeat_interleave(16, dim=1)
    v = v.repeat_interleave(16, dim=1)
    logits = torch.einsum("qhd,khd->qhk", q, k) * (128**-0.5)
    key_positions = torch.arange(k.shape[0], device="cuda")
    query_positions = values["prefix_lens"][0] + torch.arange(
        q.shape[0], device="cuda"
    )
    logits.masked_fill_(
        key_positions.reshape(1, -1) > query_positions.reshape(-1, 1, 1),
        float("-inf"),
    )
    return torch.einsum("qhk,khd->qhd", logits.softmax(-1), v)


@unittest.skipUnless(
    os.environ.get("HCU_PLUGIN_RUN_GPU_TESTS") == "1",
    "explicit HCU opt-in required",
)
class MiniMaxFlashMlaPrefillGpuTests(unittest.TestCase):
    def test_flash_mla_matches_triton_and_dense_oracle(self):
        torch.manual_seed(42)
        values = fixture()
        tuner = topk_sparse._gqa_share_sparse_fwd_kernel
        while not hasattr(tuner, "configs"):
            tuner = tuner.fn
        with (
            patch.object(tuner, "configs", [triton.Config({}, num_warps=4, num_stages=1)]),
            patch.object(tuner, "cache", {}),
        ):
            expected = reference(**values, use_tma=False)
        actual = owned.flash_prefill_with_gqa_share_sparse(**values)
        torch.cuda.synchronize()
        torch.testing.assert_close(actual, expected, rtol=0.03, atol=0.03)
        torch.testing.assert_close(actual.float(), dense_reference(values), rtol=0.05, atol=0.05)

    def test_bf16_flash_mla_graph_replays_changed_q_against_dense_oracle(self):
        torch.manual_seed(45)
        values = fixture()
        owned.flash_prefill_with_gqa_share_sparse(**values)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = owned.flash_prefill_with_gqa_share_sparse(**values)
        for magnitude in (0.25, 1.75):
            values["q"].copy_(torch.randn_like(values["q"]) * magnitude)
            graph.replay()
            torch.testing.assert_close(captured.float(), dense_reference(values), rtol=0.05, atol=0.05)

    def test_fp8_flash_mla_matches_triton_and_dense_oracle(self):
        torch.manual_seed(43)
        values = fp8_fixture()
        triton_values = dict(values)
        triton_values["q"] = (
            values["q"] / values["q_scale"]
        ).to(torch.float8_e4m3fn)
        expected = minimax_fp8_prefill.flash_prefill_with_gqa_share_sparse(
            **triton_values
        )
        actual = owned.flash_prefill_with_gqa_share_sparse(**values)
        torch.cuda.synchronize()
        torch.testing.assert_close(actual, expected, rtol=0.05, atol=0.05)
        torch.testing.assert_close(
            actual.float(), fp8_dense_reference(values), rtol=0.05, atol=0.05
        )

    def test_fp8_flash_mla_graph_replays_changed_q(self):
        torch.manual_seed(44)
        values = fp8_fixture()
        owned.flash_prefill_with_gqa_share_sparse(**values)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = owned.flash_prefill_with_gqa_share_sparse(**values)
        for magnitude in (0.25, 1.75):
            values["q"].copy_(torch.randn_like(values["q"]) * magnitude)
            graph.replay()
            expected = owned.flash_prefill_with_gqa_share_sparse(**values)
            torch.testing.assert_close(captured, expected, rtol=0.05, atol=0.05)


if __name__ == "__main__":
    unittest.main()
