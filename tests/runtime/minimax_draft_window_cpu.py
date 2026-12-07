from dataclasses import dataclass
import sys
from types import ModuleType
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from hcu_sglang.environ import register_envs
from hcu_sglang.layers.attention import minimax_sparse_backend_compat as module


register_envs()


class MiniMaxDraftWindowMetadataTests(unittest.TestCase):
    def test_query_sharded_cp_materializes_one_packed_payload(self):
        q = torch.empty((2, 2))
        k = torch.arange(8, dtype=torch.float32).reshape(2, 2, 2)
        v = k + 10
        idx_k = torch.arange(4, dtype=torch.float32).reshape(2, 1, 2)
        cp_meta = SimpleNamespace(
            actual_seq_q_prev_tensor=torch.tensor([1], dtype=torch.int32),
            actual_seq_q_next_tensor=torch.tensor([1], dtype=torch.int32),
            actual_seq_q_prev_list=[1],
            actual_seq_q_next_list=[1],
            kv_len_prev_tensor=torch.tensor([3], dtype=torch.int32),
            kv_len_next_tensor=torch.tensor([4], dtype=torch.int32),
            kv_len_prev_list=[3],
            kv_len_next_list=[4],
        )
        batch = SimpleNamespace(
            attn_cp_metadata=cp_meta,
            req_pool_indices=torch.tensor([7], dtype=torch.int32),
        )
        strategy = SimpleNamespace(
            name="zigzag",
            gather_kv_cache=Mock(
                side_effect=lambda payload, *_: torch.cat([payload, payload + 100], 0)
            ),
        )
        original = Mock(return_value="attention")
        from sglang.srt.environ import envs

        with patch(
            "sglang.srt.layers.cp.base.get_cp_strategy", return_value=strategy
        ), patch.object(
            envs.SGLANG_OPT_USE_MINIMAX_QUERY_SHARDED_CP,
            "get",
            return_value=True,
        ), patch("torch.cuda.current_stream", return_value=object()):
            result = module.around_minimax_sparse_forward_extend(
                original,
                SimpleNamespace(),
                q,
                k,
                v,
                SimpleNamespace(),
                batch,
                idx_q=q,
                idx_k=idx_k,
                idx_v=None,
            )
        self.assertEqual(result, "attention")
        strategy.gather_kv_cache.assert_called_once()
        args = original.call_args.args
        self.assertEqual(args[2].shape, (4, 2, 2))
        self.assertEqual(args[3].shape, (4, 2, 2))
        self.assertEqual(original.call_args.kwargs["idx_k"].shape, (4, 1, 2))
        forwarded_batch = original.call_args.args[5]
        self.assertIsNone(forwarded_batch.attn_cp_metadata)
        self.assertEqual(forwarded_batch.extend_seq_lens_cpu, [1, 1])
        self.assertEqual(forwarded_batch.seq_lens_cpu, [3, 4])
        torch.testing.assert_close(
            forwarded_batch.req_pool_indices,
            torch.tensor([7, 7], dtype=torch.int32),
        )
        self.assertIs(batch.attn_cp_metadata, cp_meta)
        torch.testing.assert_close(args[2][:2], k)
        torch.testing.assert_close(args[2][2:], k + 100)

    def test_hybrid_backend_exposes_stack1_shared_pool_contract(self):
        pool = object()
        req_pool = object()
        backend = SimpleNamespace()
        dense = SimpleNamespace(token_to_kv_pool=pool, req_to_token_pool=req_pool)
        sparse = SimpleNamespace(token_to_kv_pool=pool)

        self.assertEqual(
            module.after_minimax_hybrid_init(
                "result", backend, dense, sparse, [3, 4]
            ),
            "result",
        )
        self.assertIs(backend.token_to_kv_pool, pool)
        self.assertIs(backend.req_to_token_pool, req_pool)

        with self.assertRaisesRegex(RuntimeError, "must share"):
            module.after_minimax_hybrid_init(
                None,
                SimpleNamespace(),
                SimpleNamespace(token_to_kv_pool=object()),
                sparse,
                [3, 4],
            )

    def test_idle_verify_without_draft_kv_fields_uses_official_fallback(self):
        spec_info = SimpleNamespace()
        batch = SimpleNamespace(
            forward_mode=SimpleNamespace(is_idle=lambda: True),
            spec_info=spec_info,
        )
        backend = SimpleNamespace(
            is_draft_runner=False,
            sliding_window_size=None,
            forward_metadata=None,
        )

        def original(_backend, forward_batch):
            self.assertIsNone(forward_batch.spec_info.kv_indptr)
            self.assertIsNone(forward_batch.spec_info.kv_indices)
            return "fallback"

        self.assertEqual(
            module.around_triton_init_forward_metadata(original, backend, batch),
            "fallback",
        )

        active_spec = SimpleNamespace()
        active = SimpleNamespace(
            forward_mode=SimpleNamespace(is_idle=lambda: False),
            spec_info=active_spec,
        )
        original = Mock(return_value="active")
        self.assertEqual(
            module.around_triton_init_forward_metadata(original, backend, active),
            "active",
        )
        self.assertFalse(hasattr(active_spec, "kv_indptr"))

    def test_speculative_window_uses_planned_kv_indices(self):
        kv_indptr = torch.tensor([0, 4, 8], dtype=torch.int32)
        kv_indices = torch.arange(8, dtype=torch.int64)
        metadata = SimpleNamespace(
            kv_indptr=kv_indptr,
            kv_indices=kv_indices,
            num_kv_splits=torch.tensor([1, 1], dtype=torch.int32),
            window_kv_indptr=torch.zeros(3, dtype=torch.int32),
            window_kv_indices=None,
            window_num_kv_splits=None,
        )
        batch = SimpleNamespace(
            forward_mode=SimpleNamespace(is_decode_or_idle=lambda: True),
            spec_info=SimpleNamespace(kv_indptr=kv_indptr, kv_indices=kv_indices),
        )
        backend = SimpleNamespace(
            is_draft_runner=True,
            sliding_window_size=4096,
            forward_metadata=None,
        )

        def original(self, forward_batch):
            self.forward_metadata = metadata

        module.around_triton_init_forward_metadata(original, backend, batch)

        self.assertIs(metadata.window_kv_indptr, kv_indptr)
        self.assertIs(metadata.window_kv_indices, kv_indices)
        self.assertIs(metadata.window_num_kv_splits, metadata.num_kv_splits)

    def test_non_draft_backend_is_unchanged(self):
        metadata = SimpleNamespace(
            kv_indptr=torch.tensor([0, 1], dtype=torch.int32),
            kv_indices=torch.tensor([0], dtype=torch.int64),
            num_kv_splits=torch.tensor([1], dtype=torch.int32),
            window_kv_indptr=torch.zeros(2, dtype=torch.int32),
            window_kv_indices=None,
            window_num_kv_splits=None,
        )
        batch = SimpleNamespace(
            forward_mode=SimpleNamespace(is_decode_or_idle=lambda: True),
            spec_info=SimpleNamespace(
                kv_indptr=metadata.kv_indptr, kv_indices=metadata.kv_indices
            ),
        )
        backend = SimpleNamespace(
            is_draft_runner=False,
            sliding_window_size=4096,
            forward_metadata=None,
        )

        def original(self, forward_batch):
            self.forward_metadata = metadata

        module.around_triton_init_forward_metadata(original, backend, batch)

        self.assertIsNone(metadata.window_kv_indices)
        self.assertIsNone(metadata.window_num_kv_splits)

    def test_graph_metadata_uses_the_same_window_alias(self):
        kv_indptr = torch.tensor([0, 2], dtype=torch.int32)
        kv_indices = torch.arange(2, dtype=torch.int64)
        metadata = SimpleNamespace(
            kv_indptr=kv_indptr,
            kv_indices=kv_indices,
            num_kv_splits=torch.tensor([1], dtype=torch.int32),
            window_kv_indptr=torch.zeros(2, dtype=torch.int32),
            window_kv_indices=None,
            window_num_kv_splits=None,
        )
        batch = SimpleNamespace(
            forward_mode=SimpleNamespace(is_decode_or_idle=lambda: True),
            spec_info=SimpleNamespace(kv_indptr=kv_indptr, kv_indices=kv_indices),
        )
        backend = SimpleNamespace(
            is_draft_runner=True,
            sliding_window_size=4096,
            forward_metadata=None,
        )

        def original(self, forward_batch, in_capture=False):
            self.forward_metadata = metadata

        module.around_triton_init_forward_metadata_out_graph(
            original, backend, batch, in_capture=True
        )

        self.assertIs(metadata.window_kv_indices, kv_indices)
        self.assertIs(metadata.window_num_kv_splits, metadata.num_kv_splits)

    def test_multistep_scope_is_eagle3_topk1_window_only(self):
        child = SimpleNamespace(sliding_window_size=4096)
        backend = SimpleNamespace(attn_backends=[child])
        runner = SimpleNamespace(
            model_config=SimpleNamespace(
                hf_config=SimpleNamespace(architectures=["LlamaForCausalLMEagle3"])
            )
        )
        result = object()

        self.assertIs(
            module.after_triton_multistep_init(result, backend, runner, 1, 3), result
        )
        self.assertTrue(backend._hcu_m3_draft_compat)
        self.assertIs(backend._hcu_m3_model_runner, runner)

        other = SimpleNamespace(attn_backends=[child])
        other_runner = SimpleNamespace(
            model_config=SimpleNamespace(
                hf_config=SimpleNamespace(architectures=["OtherArchitecture"])
            )
        )
        module.after_triton_multistep_init(None, other, other_runner, 1, 3)
        self.assertFalse(other._hcu_m3_draft_compat)

    def test_dp_plan_uses_a_copy_and_step_zero_write_locations(self):
        @dataclass
        class SpecInfo:
            value: int

        @dataclass
        class Batch:
            global_num_tokens_cpu: object
            spec_info: object
            lora_ids: object
            sampling_info: object
            tbo_children: object
            input_ids: object
            req_pool_indices: object
            batch_size: int
            out_cache_loc: object
            prepared: bool = False

            def prepare_mlp_sync_batch(self, model_runner):
                self.prepared = True
                self.prepared_with = model_runner

        batch = Batch(
            global_num_tokens_cpu=[2, 2],
            spec_info=SpecInfo(7),
            lora_ids=["adapter"],
            sampling_info=object(),
            tbo_children=[object()],
            input_ids=torch.tensor([10, 11]),
            req_pool_indices=torch.tensor([0, 1], dtype=torch.int32),
            batch_size=2,
            out_cache_loc=torch.arange(6),
        )
        runner = object()
        backend = SimpleNamespace(
            _hcu_m3_draft_compat=True,
            _hcu_m3_model_runner=runner,
            topk=1,
            speculative_num_steps=3,
        )
        original = Mock(return_value="planned")

        result = module.around_triton_multistep_init_forward_metadata(
            original, backend, batch
        )

        self.assertEqual(result, "planned")
        planned = original.call_args.args[1]
        self.assertIsNot(planned, batch)
        self.assertIsNot(planned.spec_info, batch.spec_info)
        self.assertEqual(planned.out_cache_loc.tolist(), [0, 3])
        self.assertTrue(planned.prepared)
        self.assertIs(planned.prepared_with, runner)
        self.assertIsNone(planned.sampling_info)
        self.assertIsNone(planned.tbo_children)
        self.assertFalse(batch.prepared)

    def test_draft_extend_graph_builds_translated_window_metadata(self):
        window_indptr = torch.tensor([0, 7, 25], dtype=torch.int32)
        window_indices = torch.arange(25, dtype=torch.int64)
        window_offsets = torch.tensor([3, 2], dtype=torch.int32)
        metadata = SimpleNamespace(
            window_kv_indices=None,
            window_kv_indptr=None,
            window_kv_offsets=None,
        )
        plan = object()
        translator = object()
        token_pool = object()
        backend = SimpleNamespace(
            is_draft_runner=True,
            sliding_window_size=4096,
            forward_metadata=metadata,
            window_kv_indptr=torch.zeros(3, dtype=torch.int32),
            cuda_graph_window_kv_indices=torch.empty(100, dtype=torch.int64),
            cuda_graph_window_kv_offsets=torch.zeros(2, dtype=torch.int32),
            kv_index_translator=translator,
            token_to_kv_pool=token_pool,
        )
        batch = SimpleNamespace(
            forward_mode=SimpleNamespace(is_draft_extend_v2=lambda: True),
            batch_size=2,
            seq_lens=torch.tensor([10, 20], dtype=torch.int32),
            req_pool_indices=torch.tensor([4, 5], dtype=torch.int32),
            kv_loc_plan=plan,
            spec_info=SimpleNamespace(
                extend_seq_lens_tensor=torch.tensor([3, 2], dtype=torch.int32)
            ),
        )
        target = "sglang.srt.layers.attention.triton_backend"
        fake = ModuleType(target)
        fake.update_sliding_window_buffer = Mock(
            return_value=(window_indptr, window_indices, None, window_offsets)
        )
        with patch.dict(sys.modules, {target: fake}):
            module._sync_draft_extend_graph_metadata(backend, batch)

        update = fake.update_sliding_window_buffer
        self.assertEqual(update.call_args.args[5].tolist(), [7, 18])
        self.assertIs(update.call_args.kwargs["token_to_kv_pool"], token_pool)
        self.assertIs(metadata.window_kv_indptr, window_indptr)
        self.assertIs(metadata.window_kv_indices, window_indices)
        self.assertEqual(metadata.window_kv_offsets.tolist(), [3, 2])

    def test_multistep_common_template_uses_translator_source(self):
        class FakeKernel:
            def __getitem__(self, grid):
                self.grid = grid
                return self.launch

            def launch(self, *args, **kwargs):
                self.args = args
                self.kwargs = kwargs

        kernel = FakeKernel()
        target = "hcu_sglang.layers.attention.minimax_draft_window"
        fake = ModuleType(target)
        fake.generate_draft_decode_kv_indices_windowed_topk1 = kernel
        spec_target = "sglang.srt.speculative.spec_utils"
        fake_spec = ModuleType(spec_target)
        fake_spec.draft_kv_indices_used_len = (
            lambda seq_lens_sum, topk, batch_size, step: seq_lens_sum
            + batch_size * step
        )
        utils_target = "sglang.srt.utils"
        fake_utils = ModuleType(utils_target)
        fake_utils.next_power_of_2 = lambda value: 1 << (value - 1).bit_length()
        src = SimpleNamespace(
            row_ids=torch.tensor([4, 5]),
            ids=torch.arange(32),
            row_stride=16,
            entry_page_size=1,
            v2p=None,
        )
        translator = SimpleNamespace(read_source=Mock(return_value=src))
        spec_info = SimpleNamespace(kv_indptr=None, kv_indices=None)
        batch = SimpleNamespace(
            batch_size=2,
            seq_lens_sum=10,
            seq_lens=torch.tensor([4, 6], dtype=torch.int32),
            req_pool_indices=torch.tensor([0, 1], dtype=torch.int32),
            kv_loc_plan=object(),
            spec_info=spec_info,
        )
        kv_indices = torch.empty((3, 64), dtype=torch.int64)
        kv_indptr = torch.zeros((3, 3), dtype=torch.int32)
        backend = SimpleNamespace(
            _hcu_m3_draft_compat=True,
            _hcu_m3_draft_window_size=4096,
            cuda_graph_kv_indices=kv_indices,
            kv_indptr=kv_indptr,
            kv_index_translator=translator,
            topk=1,
            speculative_num_steps=3,
            max_context_len=100,
            page_size=64,
        )
        calls = []
        original = Mock()
        with patch.dict(
            sys.modules,
            {
                target: fake,
                spec_target: fake_spec,
                utils_target: fake_utils,
            },
        ):
            module.around_triton_multistep_common_template(
                original,
                backend,
                batch,
                None,
                lambda step, current: calls.append((step, current)),
            )

        original.assert_not_called()
        translator.read_source.assert_called_once_with(
            batch.kv_loc_plan, req_pool_indices=batch.req_pool_indices, bs=2
        )
        self.assertEqual(kernel.grid, (3, 2))
        self.assertIs(kernel.args[0], src.row_ids)
        self.assertIs(kernel.args[1], src.ids)
        self.assertEqual(kernel.kwargs["ENTRY_PAGE_SIZE"], 1)
        self.assertFalse(kernel.kwargs["TRANSLATE"])
        self.assertEqual([step for step, _ in calls], [0, 1])
        self.assertEqual(spec_info.kv_indptr.data_ptr(), kv_indptr[1].data_ptr())
        self.assertEqual(spec_info.kv_indices.data_ptr(), kv_indices[1].data_ptr())


if __name__ == "__main__":
    unittest.main()
