import os
import unittest

import torch
import triton

from hcu_sglang.environ import register_envs

register_envs()

from hcu_sglang.layers.attention import minimax_eagle_top1 as top1
from hcu_sglang.layers.attention import minimax_multi_q_verify as multi_q


@unittest.skipUnless(
    os.environ.get("HCU_PLUGIN_RUN_GPU_TESTS") == "1",
    "explicit HCU opt-in required",
)
class MiniMaxSpeculativeKernelTests(unittest.TestCase):
    def test_draft_rope_fallback_matches_stack1_split_and_graph_replay(self):
        from hcu_sglang.layers.rotary import HcuRotaryFallback
        torch.manual_seed(20261130)
        tokens, heads, dim = 4, 64, 128
        positions = torch.tensor([1, 7, 31, 127], device="cuda")
        cache = torch.randn(256, dim, device="cuda", dtype=torch.bfloat16)
        q_input = torch.randn(
            tokens, heads, dim, device="cuda", dtype=torch.bfloat16
        )
        k_input = torch.randn_like(q_input)
        q_output = torch.empty_like(q_input)
        k_output = torch.empty_like(k_input)
        fallback = HcuRotaryFallback(top1._draft_rotary_embedding)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            q_output.copy_(q_input)
            k_output.copy_(k_input)
            fallback(positions, q_output, k_output, dim, cache, True)

        for scale in (0.5, 1.75):
            q_input.copy_(torch.randn_like(q_input) * scale)
            k_input.copy_(torch.randn_like(k_input) * scale)
            positions.add_(1)
            graph.replay()
            q_reference = q_input.clone()
            k_reference = k_input.clone()
            for start in range(0, heads, 4):
                top1._draft_rotary_embedding(
                    positions,
                    q_reference[:, start : start + 4],
                    k_reference[:, start : start + 4],
                    dim,
                    cache,
                    True,
                )
            torch.cuda.synchronize()
            torch.testing.assert_close(q_output, q_reference, rtol=0, atol=0)
            torch.testing.assert_close(k_output, k_reference, rtol=0, atol=0)

    def test_fp8_lm_head_top1_matches_full_lightop_logits(self):
        from hcu_sglang.layers.quantization import compressed_fp8
        from sglang.srt.layers.quantization import fp8_utils

        fp8_utils.apply_fp8_lightop_channelwise_linear = (
            compressed_fp8.apply_fp8_lightop_channelwise_linear
        )
        torch.manual_seed(42)
        hidden = torch.randn(
            8, 6144, device="cuda", dtype=torch.bfloat16
        )
        weight = torch.randn(
            25088, 6144, device="cuda", dtype=torch.bfloat16
        )
        quantized, scales = top1.quantize_weight(weight)
        values, indices = top1.local_top1(
            hidden, quantized, scales, weight.shape[0]
        )
        logits = compressed_fp8.apply_fp8_lightop_channelwise_linear(
            hidden, quantized, scales
        ).float()
        expected_values, expected_indices = logits.max(dim=-1)
        torch.testing.assert_close(values, expected_values, rtol=0, atol=0)
        torch.testing.assert_close(
            indices.long(), expected_indices, rtol=0, atol=0
        )

        candidates = torch.stack(
            (
                torch.randn(8, 8, device="cuda"),
                torch.arange(8, device="cuda").expand(8, 8).float(),
            ),
            dim=-1,
        ).contiguous()
        selected = top1.select_candidates(candidates)
        expected = candidates[..., 0].argmax(dim=-1, keepdim=True)
        torch.testing.assert_close(selected, expected, rtol=0, atol=0)

    def test_direct_top1_graph_replay_tracks_changed_hidden_states(self):
        from hcu_sglang.layers.quantization import compressed_fp8
        from sglang.srt.layers.quantization import fp8_utils

        fp8_utils.apply_fp8_lightop_channelwise_linear = (
            compressed_fp8.apply_fp8_lightop_channelwise_linear
        )
        torch.manual_seed(7)
        hidden = torch.randn(
            4, 6144, device="cuda", dtype=torch.bfloat16
        )
        weight = torch.randn(
            25088, 6144, device="cuda", dtype=torch.bfloat16
        )
        quantized, scales = top1.quantize_weight(weight)
        positions = torch.zeros(4, device="cuda", dtype=torch.int64)
        draft_tokens = torch.zeros(
            (4, 3), device="cuda", dtype=torch.int64
        )

        warmup_stream = torch.cuda.Stream()
        warmup_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(warmup_stream):
            for _ in range(3):
                top1.local_top1(hidden, quantized, scales, weight.shape[0])
        torch.cuda.current_stream().wait_stream(warmup_stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            _, direct = top1.local_top1(
                hidden, quantized, scales, weight.shape[0]
            )
            carrier = direct[:, None].to(torch.bfloat16)
            carrier._hcu_direct_top1 = direct[:, None]
            _, captured = top1.around_draft_topk1_postprocess(
                None, carrier, positions, draft_tokens, 1
            )

        for scale in (0.25, 1.5, 3.0):
            hidden.copy_(torch.randn_like(hidden) * scale)
            positions.zero_()
            graph.replay()
            logits = compressed_fp8.apply_fp8_lightop_channelwise_linear(
                hidden, quantized, scales
            )
            expected = logits.argmax(dim=-1)
            torch.testing.assert_close(
                captured[:, 0], expected, rtol=0, atol=0
            )
            torch.testing.assert_close(
                draft_tokens[:, 1], expected, rtol=0, atol=0
            )
            torch.testing.assert_close(
                positions, torch.ones_like(positions), rtol=0, atol=0
            )

    def test_multi_query_score_matches_independent_score(self):
        from sglang.kernels.ops.attention.minimax_sparse.decode.flash_with_topk_idx import (
            _decode_score_kernel,
        )

        torch.manual_seed(42)
        requests = 2
        verify_group = 4
        batch_size = requests * verify_group
        head_dim = 128
        block_size = 128
        seq_lens = torch.tensor(
            [129, 130, 131, 132, 257, 258, 259, 260],
            device="cuda",
            dtype=torch.int32,
        )
        max_len = int(seq_lens.max())
        max_slots = requests * 512
        q = torch.randn(
            batch_size, 1, head_dim, device="cuda", dtype=torch.bfloat16
        )
        k = torch.randn(
            max_slots, 1, head_dim, device="cuda", dtype=torch.bfloat16
        )
        req_to_token = torch.stack(
            (
                torch.arange(512, device="cuda", dtype=torch.int32),
                torch.arange(512, 1024, device="cuda", dtype=torch.int32),
            )
        )
        slot_ids = torch.tensor(
            [0, 0, 0, 0, 1, 1, 1, 1],
            device="cuda",
            dtype=torch.int64,
        )
        score_shape = (1, batch_size, triton.cdiv(max_len, block_size))
        independent = torch.empty(score_shape, device="cuda", dtype=torch.float32)
        grouped = torch.empty_like(independent)
        num_chunks = 2
        common = (
            q,
            k,
            req_to_token,
            None,
            seq_lens,
            slot_ids,
            max_slots,
            None,
            1,
            head_dim,
            block_size,
            32,
            head_dim**-0.5,
            1.0,
            0,
            0,
            q.stride(0),
            q.stride(1),
            q.stride(2),
            k.stride(0),
            k.stride(1),
            k.stride(2),
            req_to_token.stride(0),
            independent.stride(0),
            independent.stride(1),
            independent.stride(2),
        )
        independent_args = list(common)
        independent_args[3] = independent
        independent_args[7] = batch_size
        _decode_score_kernel[(batch_size * num_chunks, 1)](
            *independent_args,
            NUM_KV_CHUNKS=num_chunks,
            SCORE_TYPE="max",
            SKIP_TRIVIAL_TOPK_SCORE=False,
            IS_FP8=False,
        )
        grouped_args = list(common)
        grouped_args[3] = grouped
        grouped_args[7] = requests
        multi_q._multi_q_score[(requests * num_chunks, 1)](
            *grouped_args,
            NUM_KV_CHUNKS=num_chunks,
            VERIFY_GROUP_SIZE=verify_group,
            SCORE_TYPE="max",
            SKIP_TRIVIAL_TOPK_SCORE=False,
            IS_FP8=False,
        )
        torch.cuda.synchronize()
        for row, length in enumerate(seq_lens.tolist()):
            blocks = (length + block_size - 1) // block_size
            torch.testing.assert_close(
                grouped[:, row, :blocks],
                independent[:, row, :blocks],
                rtol=0,
                atol=0,
            )


if __name__ == "__main__":
    unittest.main()
