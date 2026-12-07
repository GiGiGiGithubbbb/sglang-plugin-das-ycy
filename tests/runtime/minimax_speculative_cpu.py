import json
import os
import contextlib
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from hcu_sglang.environ import register_envs
from hcu_sglang import speculative_vp
from hcu_sglang.layers.attention import minimax_eagle_top1 as top1
from hcu_sglang.layers.attention import minimax_multi_q_verify as multi_q


register_envs()


class FakeKernel:
    def __init__(self):
        self.calls = []

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            self.calls.append((grid, args, kwargs))
            return "launched"

        return launch


class MiniMaxSpeculativeCompatibilityTests(unittest.TestCase):
    def test_accept_trace_boundary_is_opt_in_and_records_verify_result(self):
        batch = SimpleNamespace(
            forward_mode=SimpleNamespace(is_idle=lambda: False),
            spec_info=SimpleNamespace(
                draft_token=torch.tensor([[7, 8]]),
            ),
            seq_lens=torch.tensor([10]),
        )
        result = SimpleNamespace(
            next_token_ids=torch.tensor([[9, 10]]),
            accept_lens=torch.tensor([2]),
            accept_index=torch.tensor([[0, 1]]),
            logits_output=SimpleNamespace(
                next_token_logits=torch.tensor([[0.1, 0.9], [0.8, 0.2]])
            ),
        )
        original = Mock(return_value=result)

        self.assertIs(
            top1.around_run_eagle_verify(original, batch),
            result,
        )
        original.assert_called_once_with(batch)

        with tempfile.TemporaryDirectory() as directory, patch.object(
            top1, "_accept_trace_dir", return_value=directory
        ), patch.dict(os.environ, {"LOCAL_RANK": "2"}):
            self.assertIs(
                top1.around_run_eagle_verify(original, batch),
                result,
            )
            files = list(__import__("pathlib").Path(directory).glob("*.jsonl"))
            self.assertEqual(len(files), 1)
            payload = json.loads(files[0].read_text().splitlines()[0])
            self.assertEqual(payload["rank"], "2")
            self.assertEqual(payload["draft_token"], [[7, 8]])
            self.assertEqual(payload["next_token_ids"], [[9, 10]])
            self.assertEqual(payload["target_argmax"], [1, 0])
            self.assertEqual(payload["accept_lens"], [2])
            self.assertEqual(payload["accept_index"], [[0, 1]])

    def test_top1_and_vp_draft_forward_registration_is_mutually_exclusive(self):
        target = (
            "sglang.srt.speculative.eagle_worker_v2."
            "EagleDraftWorker.draft_forward"
        )
        with patch.object(speculative_vp, "is_hcu", return_value=True), patch(
            "sglang.srt.plugins.hook_registry.HookRegistry.register"
        ) as register, patch.object(top1, "enabled", return_value=True):
            speculative_vp.register_hooks()
        self.assertNotIn(target, [call.args[0] for call in register.call_args_list])

        with patch.object(speculative_vp, "is_hcu", return_value=True), patch(
            "sglang.srt.plugins.hook_registry.HookRegistry.register"
        ) as register, patch.object(top1, "enabled", return_value=False):
            speculative_vp.register_hooks()
        self.assertEqual(
            [call.args[0] for call in register.call_args_list].count(target), 1
        )

    def test_top1_scope_and_fallback(self):
        rotary = SimpleNamespace(
            dtype=torch.bfloat16,
            cos_sin_cache=torch.ones(8, 128, dtype=torch.float32),
            use_fallback_kernel=False,
        )
        model = SimpleNamespace(
            model=SimpleNamespace(
                layers=[
                    SimpleNamespace(
                        self_attn=SimpleNamespace(rotary_emb=rotary)
                    )
                ]
            )
        )
        model.register_buffer = lambda name, value, persistent: setattr(
            model, name, value
        )
        with patch.dict(
            os.environ, {"SGLANG_OPT_USE_EAGLE3_LM_HEAD_TOP1": "1"}
        ), patch.object(top1, "get_gcn_arch", return_value="gfx938"):
            result = object()
            self.assertIs(top1.after_eagle_init(result, model), result)
        self.assertTrue(model._hcu_fp8_lm_head_top1)
        self.assertIsNone(model._hcu_fp8_lm_head_weight)
        self.assertIsNone(model._hcu_fp8_lm_head_scale)
        from hcu_sglang.layers.rotary import HcuRotaryFallback

        self.assertEqual(rotary.cos_sin_cache.dtype, torch.bfloat16)
        self.assertTrue(rotary.use_fallback_kernel)
        self.assertIsInstance(rotary.fallback_rotary_embedding, HcuRotaryFallback)
        self.assertTrue(rotary.fallback_rotary_embedding.split_heads)
        self.assertIs(
            rotary.fallback_rotary_embedding.original,
            top1._draft_rotary_embedding,
        )

        model._hcu_fp8_lm_head_top1 = False
        original = Mock(return_value="native")
        batch = object()
        self.assertEqual(
            top1.around_eagle_forward(
                original,
                model,
                torch.tensor([1]),
                torch.tensor([0]),
                batch,
            ),
            "native",
        )
        original.assert_called_once()

    def test_direct_top1_bypasses_full_logits_postprocess(self):
        direct = torch.tensor([[17], [29]], dtype=torch.int64)
        carrier = direct.to(torch.float32)
        carrier._hcu_direct_top1 = direct
        positions = torch.tensor([10, 20], dtype=torch.int64)
        draft_tokens = torch.zeros((2, 3), dtype=torch.int64)
        original = Mock()

        probabilities, indices = top1.around_draft_topk1_postprocess(
            original,
            carrier,
            positions,
            draft_tokens,
            1,
        )

        original.assert_not_called()
        self.assertEqual(indices.tolist(), [[17], [29]])
        self.assertEqual(probabilities.tolist(), [[1.0], [1.0]])
        self.assertEqual(positions.tolist(), [11, 21])
        self.assertEqual(draft_tokens[:, 1].tolist(), [17, 29])
        self.assertTrue(getattr(indices, "_hcu_direct_top1", False))

        check = Mock(return_value="checked")
        self.assertEqual(
            top1.around_draft_oob_check(
                check, indices, 0, carrier.shape[-1], "direct top1"
            ),
            "checked",
        )
        self.assertGreaterEqual(check.call_args.args[2], 200064)

        with patch.dict(
            os.environ, {"SGLANG_OPT_USE_EAGLE3_LM_HEAD_TOP1": "1"}
        ):
            graph_slice = carrier[:]
            graph_positions = torch.tensor([30, 40], dtype=torch.int64)
            _, graph_indices = top1.around_draft_topk1_postprocess(
                original,
                graph_slice,
                graph_positions,
            )
        self.assertEqual(graph_indices.tolist(), [[17], [29]])
        self.assertEqual(graph_positions.tolist(), [31, 41])

    def test_direct_top1_seeds_prefill_and_decode_chains(self):
        direct = torch.tensor([[17001], [29003]], dtype=torch.int64)
        carrier = direct.to(torch.float32)
        carrier._hcu_direct_top1 = direct
        original_renorm = Mock()

        with patch.dict(
            os.environ, {"SGLANG_OPT_USE_EAGLE3_LM_HEAD_TOP1": "1"}
        ):
            probs = top1.around_worker_renorm_draft_probs(
                original_renorm,
                carrier,
                object(),
                False,
            )
            topk_p, topk_index = top1.around_worker_fast_topk(
                Mock(), probs, 1, -1
            )
            graph_slice = carrier[:]
            decode_p, decode_index = top1.around_worker_argmax_only(
                Mock(), graph_slice
            )

        original_renorm.assert_not_called()
        self.assertEqual(topk_index.tolist(), direct.tolist())
        self.assertEqual(decode_index.tolist(), direct.tolist())
        self.assertEqual(topk_p.tolist(), [[1.0], [1.0]])
        self.assertEqual(decode_p.tolist(), [[1.0], [1.0]])

    def test_direct_top1_worker_hooks_preserve_normal_logits(self):
        logits = torch.randn(2, 16)
        renorm = Mock(return_value="renorm")
        topk_fn = Mock(return_value="topk")
        argmax = Mock(return_value="argmax")

        self.assertEqual(
            top1.around_worker_renorm_draft_probs(
                renorm, logits, "sampling", False
            ),
            "renorm",
        )
        self.assertEqual(
            top1.around_worker_fast_topk(topk_fn, logits, 1, -1),
            "topk",
        )
        self.assertEqual(
            top1.around_worker_argmax_only(argmax, logits),
            "argmax",
        )
        renorm.assert_called_once_with(logits, "sampling", False)
        topk_fn.assert_called_once_with(logits, 1, -1)
        argmax.assert_called_once_with(logits)

    def test_direct_top1_worker_consumes_formal_proposal_field(self):
        from sglang.srt.speculative import eagle_worker_v2 as eagle_worker

        outputs = [
            SimpleNamespace(
                logits_output=SimpleNamespace(
                    draft_topk_index=torch.tensor([[11], [12]]),
                    hidden_states=torch.full((2, 3), 11.0),
                )
            ),
            SimpleNamespace(
                logits_output=SimpleNamespace(
                    draft_topk_index=torch.tensor([[21], [22]]),
                    hidden_states=torch.full((2, 3), 21.0),
                )
            ),
        ]
        worker = SimpleNamespace(
            topk=1,
            hot_token_id=None,
            speculative_num_steps=3,
            index_share_for_mtp_iteration=False,
            seed_dsa_topk_from_draft_extend=False,
            draft_attn_backend=SimpleNamespace(attn_backends=[object(), object()]),
            draft_runner=SimpleNamespace(
                forward=Mock(side_effect=outputs),
                canary_manager=None,
                model_config=SimpleNamespace(model_is_mrope=False),
            ),
            _topk1_parents_prealloc=torch.zeros((8, 3), dtype=torch.int64),
            _topk1_score_indices_prealloc=torch.zeros((8, 3), dtype=torch.int64),
        )
        spec_info = SimpleNamespace(
            topk_index=torch.tensor([[1], [2]]),
            hidden_states=torch.zeros((2, 3)),
        )
        batch = SimpleNamespace(
            spec_info=spec_info,
            out_cache_loc=torch.arange(6),
            batch_size=2,
            input_ids=None,
            positions=torch.zeros(2, dtype=torch.int64),
            forward_mode=SimpleNamespace(is_idle=lambda: False),
        )

        with patch.object(top1, "enabled", return_value=True), patch(
            "sglang.srt.runtime_context.get_spec",
            return_value=SimpleNamespace(speculative_use_rejection_sampling=False),
        ), patch.object(
            eagle_worker,
            "per_step_draft_out_cache_loc",
            return_value=[torch.tensor([0, 1]), torch.tensor([2, 3])],
        ), patch.object(
            eagle_worker.IndexTopKShareState,
            "mtp_iteration",
            return_value=contextlib.nullcontext(),
        ), patch.object(
            eagle_worker, "forward_context", return_value=contextlib.nullcontext()
        ), patch.object(eagle_worker, "ForwardContext", return_value=object()):
            _, _, draft_tokens, draft_probs = top1.around_worker_draft_forward(
                Mock(), worker, batch
            )

        self.assertEqual(draft_tokens.tolist(), [[1, 11, 21], [2, 12, 22]])
        self.assertIsNone(draft_probs)
        self.assertEqual(batch.positions.tolist(), [2, 2])
        torch.testing.assert_close(
            spec_info.hidden_states, outputs[0].logits_output.hidden_states
        )

    def test_direct_top1_decode_consumes_formal_proposal_field(self):
        from sglang.srt.speculative import eagle_worker_v2 as eagle_worker

        hidden = torch.arange(8, dtype=torch.float32).reshape(2, 4).t()
        next_draft_input = SimpleNamespace(
            topk_p=None,
            topk_index=None,
            hidden_states=None,
            cuda_graph_compatible=None,
        )
        batch_result = SimpleNamespace(
            prepared_draft_extend_inputs=(
                torch.tensor([1, 2]),
                torch.tensor([3, 7]),
                torch.tensor([31, 41]),
            ),
            accept_lens=torch.tensor([2, 3]),
            logits_output=SimpleNamespace(hidden_states=hidden),
            next_draft_input=next_draft_input,
        )
        proposal = torch.arange(8, dtype=torch.int64).reshape(8, 1)
        draft_hidden = torch.arange(32, dtype=torch.float32).reshape(8, 4)
        forward_batch = SimpleNamespace(
            input_ids=torch.arange(8), spec_info=SimpleNamespace()
        )
        worker = SimpleNamespace(
            topk=1,
            hot_token_id=None,
            device="cpu",
            speculative_num_draft_tokens=4,
            plan_stream=None,
            plan_stream_ctx=contextlib.nullcontext(),
            cuda_graph_runner_for_draft_extend=None,
            seed_dsa_topk_from_draft_extend=False,
            draft_runner=SimpleNamespace(
                canary_manager=None,
                forward=Mock(
                    return_value=SimpleNamespace(
                        logits_output=SimpleNamespace(
                            draft_topk_index=proposal,
                            hidden_states=draft_hidden,
                        )
                    )
                ),
            ),
        )
        batch = SimpleNamespace(seq_lens=[10, 20])
        observed = {}

        def prepare(draft_input, *args, **kwargs):
            observed["hidden"] = draft_input.hidden_states
            return forward_batch

        with patch.object(top1, "enabled", return_value=True), patch(
            "sglang.srt.runtime_context.get_spec",
            return_value=SimpleNamespace(speculative_use_rejection_sampling=False),
        ), patch.object(eagle_worker, "prepare_for_draft_extend", side_effect=prepare):
            result = top1.around_worker_draft_extend_decode(
                Mock(), worker, batch, batch_result
            )

        self.assertIsNone(result)
        self.assertIsNot(observed["hidden"], hidden)
        self.assertTrue(observed["hidden"].is_contiguous())
        torch.testing.assert_close(observed["hidden"], hidden)
        self.assertEqual(next_draft_input.topk_index.tolist(), [[3], [7]])
        self.assertEqual(next_draft_input.topk_p.tolist(), [[1.0], [1.0]])
        torch.testing.assert_close(
            next_draft_input.hidden_states, draft_hidden[[3, 7]]
        )
        self.assertTrue(next_draft_input.cuda_graph_compatible)

    def test_decode_target_hidden_clone_falls_back_while_disabled(self):
        hidden = torch.arange(8, dtype=torch.float32).reshape(2, 4).t()
        batch_result = SimpleNamespace(
            logits_output=SimpleNamespace(hidden_states=hidden)
        )
        original = Mock(return_value="official")

        with patch.dict(
            os.environ, {"SGLANG_OPT_USE_EAGLE3_LM_HEAD_TOP1": "0"}
        ):
            result = top1.around_worker_draft_extend_decode(
                original, "worker", "batch", batch_result
            )

        self.assertEqual(result, "official")
        self.assertIs(original.call_args.args[2].logits_output.hidden_states, hidden)
        self.assertIs(batch_result.logits_output.hidden_states, hidden)

    def test_score_dispatcher_preserves_normal_and_groups_verify(self):
        original = FakeKernel()
        grouped = FakeKernel()
        multi_q.ScoreKernel.original = original
        args = [object()] * 26
        args[1] = SimpleNamespace(shape=(1024, 1, 128))
        args[7] = 8
        kwargs = {
            "NUM_KV_CHUNKS": 32,
            "SCORE_TYPE": "max",
            "SKIP_TRIVIAL_TOPK_SCORE": False,
            "IS_FP8": False,
        }

        self.assertEqual(
            multi_q.ScoreKernel[(256, 1)](*args, **kwargs), "launched"
        )
        self.assertEqual(original.calls[0][0], (256, 1))

        token = multi_q._verify_group_size.set(4)
        try:
            with patch.object(multi_q, "_multi_q_score", grouped):
                self.assertEqual(
                    multi_q.ScoreKernel[(256, 1)](*args, **kwargs),
                    "launched",
                )
        finally:
            multi_q._verify_group_size.reset(token)
        grid, launch_args, launch_kwargs = grouped.calls[0]
        self.assertEqual(grid, (512, 1))
        self.assertEqual(launch_args[7], 2)
        self.assertEqual(launch_kwargs["NUM_KV_CHUNKS"], 256)
        self.assertEqual(launch_kwargs["VERIFY_GROUP_SIZE"], 4)

    def test_forward_decode_context_is_scoped(self):
        mode = SimpleNamespace(is_target_verify=lambda: True)
        batch = SimpleNamespace(forward_mode=mode)
        backend = SimpleNamespace(speculative_num_draft_tokens=4)
        seen = []

        def original(*args, **kwargs):
            seen.append(multi_q._verify_group_size.get())
            return "verified"

        with patch.dict(
            os.environ,
            {"SGLANG_OPT_USE_MINIMAX_MULTI_Q_VERIFY_SCORE": "1"},
        ):
            result = multi_q.around_forward_decode(
                original,
                backend,
                object(),
                object(),
                object(),
                object(),
                batch,
            )
        self.assertEqual(result, "verified")
        self.assertEqual(seen, [4])
        self.assertEqual(multi_q._verify_group_size.get(), 1)


if __name__ == "__main__":
    unittest.main()
