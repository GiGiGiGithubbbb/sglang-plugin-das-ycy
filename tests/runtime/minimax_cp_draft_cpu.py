import contextlib
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from sglang.srt import runtime_context
from sglang.srt.distributed import parallel_state
from sglang.srt.mem_cache import memory_pool
from sglang.srt.speculative import eagle_worker_v2 as eagle
from sglang.srt.speculative import spec_utils


class MiniMaxCPDraftTests(unittest.TestCase):
    def setUp(self):
        self.stack = contextlib.ExitStack()
        self.addCleanup(self.stack.close)
        self.parallel = runtime_context.ParallelContext()
        self.attn_group = SimpleNamespace(world_size=1, rank_in_group=0)
        self.target_group = SimpleNamespace(world_size=8, rank_in_group=0)
        self.parallel.override_permanently(
            tp_size=8, tp_rank=0, tp_group=self.target_group,
            attn_tp_size=1, attn_tp_rank=0, attn_tp_group=self.attn_group,
            attn_cp_size=8, attn_cp_rank=0, attn_cp_group=self.target_group,
            attn_dp_size=1, attn_dp_rank=0, attn_dp_enabled=False,
            moe_ep_size=8, moe_ep_rank=0, moe_ep_group=self.target_group,
            moe_dp_size=1, moe_tp_size=1, moe_tp_rank=0, pp_size=1,
        )
        self.spec = SimpleNamespace(
            speculative_eagle_topk=1, speculative_use_rejection_sampling=False,
            speculative_num_steps=3, speculative_num_draft_tokens=4,
            speculative_algorithm="EAGLE3",
        )
        self.target = SimpleNamespace(
            model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type="minimax_m3_vl")),
            model_runner=SimpleNamespace(model_config=SimpleNamespace(context_len=8192)),
            random_seed=20261130,
        )
        for module in (runtime_context, parallel_state, spec_utils, eagle):
            self.stack.enter_context(patch.object(module, "get_parallel", return_value=self.parallel))
        self.stack.enter_context(patch.object(eagle, "get_spec", return_value=self.spec))
        self.stack.enter_context(patch.object(runtime_context, "get_spec", return_value=self.spec))
        self.disagg = SimpleNamespace(disaggregation_mode="prefill")
        self.stack.enter_context(patch.object(runtime_context, "get_disagg", return_value=self.disagg))
        self.stack.enter_context(patch.object(parallel_state, "get_flags", return_value=SimpleNamespace(
            dp=SimpleNamespace(scoped_gather_slot=None, enabled=False))))
        self.stack.enter_context(patch.object(parallel_state, "_TP", self.target_group))
        self.stack.enter_context(patch.object(parallel_state, "_TP_STATE_PATCHED", False))
        self.stack.enter_context(patch.object(eagle, "get_device", return_value=SimpleNamespace(device="cpu")))
        self.stack.enter_context(patch.object(eagle, "get_plan_stream", return_value=(None, None)))
        self.stack.enter_context(patch.object(eagle, "get_pp_stage_load_group", return_value=None))
        for name in ("draft_pp_context", "speculative_moe_backend_context",
                     "speculative_moe_a2a_backend_context", "draft_model_build_scope"):
            self.stack.enter_context(patch.object(eagle, name, side_effect=contextlib.nullcontext))
        for name in ("_rebuild_topk1_chain_buffers", "_init_dsa_index_share_state"):
            self.stack.enter_context(patch.object(eagle.EagleDraftWorker, name))
        self.worker_factory = self.stack.enter_context(patch.object(eagle, "TpModelWorker", side_effect=self.make_worker))

    def make_worker(self, **kwargs):
        return SimpleNamespace(model_runner=SimpleNamespace(kv_heads=64 // self.parallel.tp_size))

    def construct(self, around=None):
        worker = eagle.EagleDraftWorker.__new__(eagle.EagleDraftWorker)
        constructor = eagle.EagleDraftWorker.__init__
        if around is None:
            constructor(worker, SimpleNamespace(), 0, 12345, self.target)
        else:
            around(constructor, worker, SimpleNamespace(), 0, 12345, self.target)
        return worker

    def write_kv(self, worker, tokens=4):
        heads = 64 // self.parallel.attn_tp_size
        keys = torch.arange(tokens * worker.draft_runner.kv_heads * 128, dtype=torch.float32).reshape(
            tokens, worker.draft_runner.kv_heads, 128)
        cache = torch.zeros(tokens, heads, 128)
        values = keys + 1
        value_cache = torch.zeros_like(cache)

        def store(k, v, kc, vc, indices, **kwargs):
            kc[indices] = k
            vc[indices] = v

        with patch.object(memory_pool, "_is_hip", True), patch.object(
            memory_pool, "can_use_store_cache", return_value=True
        ), patch.object(memory_pool, "store_cache", side_effect=store):
            memory_pool._set_kv_buffer_impl(
                keys, values, cache, value_cache, torch.arange(tokens),
                heads * 128, torch.float32, None, tokens,
            )
        torch.testing.assert_close(cache, keys)
        torch.testing.assert_close(value_cache, values)

    def test_official_cp8_constructor_reproduces_real_kv_store_failure(self):
        worker = self.construct()
        self.assertEqual(worker.draft_runner.kv_heads, 8)
        self.assertFalse(worker.draft_owns_attention)
        with self.assertRaisesRegex(RuntimeError, "8192.*4096"):
            self.write_kv(worker)

    def test_cp_constructor_and_runtime_context_match_pool(self):
        from hcu_sglang.speculative_minimax_cp import around_draft_init

        worker = self.construct(around_draft_init)
        self.assertEqual(worker.draft_runner.kv_heads, 64)
        self.assertTrue(worker.draft_owns_attention)
        self.assertEqual(self.parallel.tp_size, 8)
        self.assertEqual(self.parallel.attn_cp_size, 8)
        self.write_kv(worker)
        self.write_kv(worker, tokens=0)
        with spec_utils.draft_tp_context(worker.draft_owns_attention):
            self.assertEqual(self.parallel.tp_size, 1)
            self.assertEqual(self.parallel.attn_cp_size, 1)
            self.assertEqual(self.parallel.moe_ep_size, 1)
        self.assertIs(parallel_state._TP, self.target_group)

    def test_fallback_preserves_effective_original_and_arguments(self):
        from hcu_sglang.speculative_minimax_cp import around_draft_init

        for changes in ({"attn_cp_size": 1, "attn_tp_size": 8,
                         "attn_cp_group": self.attn_group, "attn_tp_group": self.target_group}, {"pp_size": 2},
                        {"attn_dp_enabled": True}):
            with self.subTest(changes=changes), self.parallel.override(**changes):
                original = Mock(return_value="effective")
                self.assertEqual(around_draft_init(original, None, "args", 2, 3, self.target), "effective")
                original.assert_called_once_with(None, "args", 2, 3, self.target)
        for obj, name, value in ((self.spec, "speculative_algorithm", "STANDALONE"),
                                 (self.disagg, "disaggregation_mode", "decode"),
                                 (self.target.model_config.hf_config, "model_type", "other")):
            with self.subTest(name=name), patch.object(obj, name, value):
                original = Mock(return_value="effective")
                self.assertEqual(around_draft_init(original, None, "args", 2, 3, self.target), "effective")
                original.assert_called_once_with(None, "args", 2, 3, self.target)

    def test_selected_path_keeps_previous_wrapper_and_restores_on_error(self):
        from hcu_sglang.speculative_minimax_cp import around_draft_init

        seen = []

        def effective(*args):
            seen.append((self.parallel.tp_size, self.parallel.attn_cp_size))
            raise ValueError("prior wrapper")

        with self.assertRaisesRegex(ValueError, "prior wrapper"):
            around_draft_init(effective, None, None, 0, 12345, self.target)
        self.assertEqual(seen, [(1, 1)])
        self.assertEqual(self.parallel.tp_size, 8)
        self.assertEqual(self.parallel.attn_cp_size, 8)
        self.assertFalse(parallel_state._TP_STATE_PATCHED)

    def test_cached_cp_strategy_is_inactive_in_attention_owning_draft_scope(self):
        from hcu_sglang import cp_runtime
        from sglang.srt.model_executor.forward_batch_info import ForwardMode

        strategy = cp_runtime.C.ZigzagCPStrategy(8)
        batch = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND, input_ids=torch.arange(192),
            extend_seq_lens_cpu=[192], seq_lens_cpu=[192],
            global_cp_num_tokens_cpu=[32], attn_cp_metadata=None,
        )
        with patch.object(cp_runtime, "enable_cp_v2", return_value=True), patch.object(
            cp_runtime.C, "get_cp_strategy", return_value=strategy
        ), patch.object(cp_runtime.C, "get_parallel", return_value=self.parallel):
            self.assertTrue(cp_runtime.is_cp_active(batch))
            with spec_utils.draft_tp_context(True):
                self.assertEqual(strategy.cp_size, 8)
                self.assertEqual(self.parallel.attn_cp_size, 1)
                self.assertFalse(cp_runtime.is_cp_active(batch))
            self.assertTrue(cp_runtime.is_cp_active(batch))


if __name__ == "__main__":
    unittest.main()
