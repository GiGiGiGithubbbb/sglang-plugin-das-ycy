# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

from importlib.util import find_spec
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, call, patch

from hcu_sglang.models.qwen import qwen4_verify_attention as verify
from hcu_sglang.models.qwen.released_config import normalize_released_config


BF16 = object()
E5M2 = object()


def released_config():
    config = normalize_released_config({
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "model_type": "qwen4_moe",
        "text_config": {
            "hidden_size": 2048,
            "num_hidden_layers": 40,
            "hc_count": 4,
            "hc_lowrank": 256,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "moe_intermediate_size": 512,
            "ngram_vocab_size_base": 10_000_000,
        },
    })
    config["text_config"] = NS(**config["text_config"])
    return NS(**config, get_text_config=lambda: config["text_config"])


class Qwen4VerifyAttentionHookTests(unittest.TestCase):
    def setUp(self):
        self.layer = NS(alt_stream=None)
        self.positions = object()
        self.hidden_states = object()
        self.batch = NS()
        self.args = self.layer, self.positions, self.hidden_states, self.batch

    def test_main_page_writer_runs_once_per_forward_and_per_source(self):
        table = NS(shape=(49, 73799), new_empty=Mock(side_effect=[object(), object(), object()]))
        requests = object()
        other_requests = object()
        plan = NS(row_ids=NS(shape=(128,)), main_page_inputs=(table, requests))
        other_plan = NS(row_ids=plan.row_ids, main_page_inputs=(table, other_requests))
        self.assertEqual(verify._main_pages(plan), (None, None))
        with verify.verify_page_scope():
            block_table, writer = verify._main_pages(plan)
            self.assertEqual(writer, (table, requests, block_table))
            self.assertEqual(verify._main_pages(plan), (block_table, None))
            other_table, other_writer = verify._main_pages(other_plan)
            self.assertIsNot(other_table, block_table)
            self.assertEqual(other_writer, (table, other_requests, other_table))
            self.assertEqual(verify._main_pages(other_plan), (other_table, None))
        self.assertEqual(verify._main_pages(plan), (None, None))
        with verify.verify_page_scope():
            next_table, next_writer = verify._main_pages(plan)
            self.assertIsNot(next_table, block_table)
            self.assertEqual(next_writer, (table, requests, next_table))
        self.assertEqual(table.new_empty.call_args_list, [call((128, 1154))] * 3)

    def test_main_page_inputs_require_the_same_graph_row_mapping(self):
        requests = NS(shape=(8,), dtype=object(), device=object(),
                      is_contiguous=lambda: True, data_ptr=lambda: 17)
        token_ids = NS(shape=requests.shape, dtype=requests.dtype, device=requests.device,
                       is_contiguous=requests.is_contiguous, data_ptr=lambda: 23)
        table = NS(ndim=2, shape=(3, 400), dtype=requests.dtype, device=requests.device)
        indexer = object()
        meta = NS(indexer_metadata=indexer, is_cuda_graph=True, token_to_batch_idx=token_ids,
                  row_req_pool_indices=requests)
        sparse = NS(_resolve_metadata=lambda batch: meta, req_to_token_pool=NS(req_to_token=table))
        with patch.dict(sys.modules, {"torch": NS(int32=requests.dtype)}):
            self.assertEqual(verify._main_page_inputs(sparse, indexer, token_ids, self.batch), (table, requests))
            self.assertIsNone(verify._main_page_inputs(sparse, object(), token_ids, self.batch))
            self.assertIsNone(verify._main_page_inputs(sparse, indexer, requests, self.batch))
            meta.is_cuda_graph = False
            self.assertIsNone(verify._main_page_inputs(sparse, indexer, token_ids, self.batch))

    def test_fallback_calls_current_wrapped_attention_once_with_same_arguments(self):
        baseline = Mock(return_value=object())
        with patch.object(verify, "_plan", return_value=None) as plan:
            with patch.object(verify, "_run") as run:
                result = verify.around_self_attention(baseline, *self.args)

        self.assertIs(result, baseline.return_value)
        plan.assert_called_once_with(*self.args)
        baseline.assert_called_once_with(*self.args)
        run.assert_not_called()

    def test_accepted_plan_calls_fusion_and_preserves_return_value(self):
        baseline = Mock()
        launch_plan = object()
        with patch.object(verify, "_plan", return_value=launch_plan) as plan:
            with patch.object(verify, "_run", return_value=object()) as run:
                result = verify.around_self_attention(baseline, *self.args)

        self.assertIs(result, run.return_value)
        plan.assert_called_once_with(*self.args)
        run.assert_called_once_with(*self.args, launch_plan)
        baseline.assert_not_called()

    def test_launch_failure_does_not_retry_through_current_wrapped_attention(self):
        baseline = Mock()
        failure = RuntimeError("error after a cache write")
        with patch.object(verify, "_plan", return_value=object()):
            with patch.object(verify, "_run", side_effect=failure):
                with self.assertRaises(RuntimeError) as raised:
                    verify.around_self_attention(baseline, *self.args)

        self.assertIs(raised.exception, failure)
        baseline.assert_not_called()

    def test_modes_outside_target_verify_keep_original_path(self):
        self.layer._hcu_qwen4_verify_weight = object()
        for forward_mode in ("prefill", "decode", "draft_extend"):
            with self.subTest(forward_mode=forward_mode):
                self.batch.forward_mode = NS(
                    is_target_verify=lambda: False,
                    name=forward_mode,
                )
                baseline = Mock(return_value=object())
                with patch.dict(sys.modules, {"torch": NS()}):
                    with patch.object(verify, "_run") as run:
                        result = verify.around_self_attention(baseline, *self.args)
                self.assertIs(result, baseline.return_value)
                baseline.assert_called_once_with(*self.args)
                run.assert_not_called()

    def test_fused_attention_writes_cache_before_selection_and_passes_logical_bounds(self):
        hidden = NS(shape=(8, 2048), device=object())
        batch = NS(out_cache_loc=object())
        projection, prepared, expanded = object(), NS(
            index_query=object(), query=object(), gate=object(),
        ), object()
        plan = verify.VerifyPlan(
            weight=object(), width=4, pool=NS(qsa_ring_size=8),
            cos_sin=object(), q_norm=object(), k_norm=object(),
            index_q_norm=object(), index_k_norm=object(),
            state_slots=object(), group_slots=object(), write_slots=object(),
            key_ring=object(), rope_ring=object(), compressed_k=Mock(),
            page_table=object(), row_ids=object(), positions=object(), bounds=object(),
            key_cache=object(), value_cache=object(),
        )
        operations = Mock()
        operations.project.return_value = projection
        operations.prepare.return_value = prepared
        operations.select.return_value = expanded
        operations.output.return_value = (object(), None)

        def attend(*args, **kwargs):
            self.assertEqual(args, (prepared.query, None, None, batch))
            self.assertEqual(kwargs, dict(save_kv_cache=False, topk_indices=expanded))
            self.assertTrue(verify.already_masked(expanded))
            self.assertFalse(verify.already_masked(object()))
            return operations.attend(*args, **kwargs)

        layer = NS(attn=attend, o_proj=operations.output, layer_id=7)
        modules = {
            "sglang.kernels.ops.elementwise.elementwise": NS(fused_sigmoid_mul=operations.gate),
            "hcu_sglang.kernels.attention.qwen4_attention_prep": NS(
                prepare_qwen4_verify=operations.prepare,
            ),
            "hcu_sglang.kernels.attention.qwen4_qkvg_qsa": NS(
                project_qkvg_qsa_packed=operations.project,
            ),
            "hcu_sglang.kernels.attention.qwen4_qsa_selector": NS(
                select_qwen4_qsa_tokens=operations.select,
            ),
        }
        with patch.dict(sys.modules, modules):
            result = verify._run(layer, self.positions, hidden, batch, plan)

        self.assertEqual(operations.mock_calls, [
            call.project(hidden, plan.weight),
            call.prepare(
                projection, self.positions, plan.cos_sin, plan.q_norm, plan.k_norm,
                plan.index_q_norm, plan.index_k_norm, plan.state_slots, plan.group_slots,
                plan.write_slots, plan.key_ring, plan.rope_ring, plan.compressed_k,
                out_cache_loc=batch.out_cache_loc, key_cache=plan.key_cache,
                value_cache=plan.value_cache, tokens_per_request=4, ring_stride=8,
            ),
            call.select(
                prepared.index_query, plan.compressed_k.view.return_value, plan.page_table,
                plan.row_ids, plan.positions, plan.bounds,
                deterministic=True, row_sequence_lengths=plan.bounds,
            ),
            call.attend(prepared.query, None, None, batch, save_kv_cache=False, topk_indices=expanded),
            call.gate(operations.attend.return_value, prepared.gate, inplace=True),
            call.output(operations.gate.return_value),
        ])
        plan.compressed_k.view.assert_called_once_with(-1, 16, 1, 128)
        self.assertIs(result, operations.output.return_value[0])
        self.assertFalse(verify.already_masked(expanded))


class Qwen4VerifyModelScopeTests(unittest.TestCase):
    def setUp(self):
        self.layer = NS(is_qsa=True, qkv_proj=NS(weight=NS(is_cuda=True)))
        self.other_layer = NS(is_qsa=False, qkv_proj=NS(weight=NS(is_cuda=True)))
        self.runner = NS(
            is_draft_worker=False,
            model_config=NS(hf_config=released_config(), dtype=BF16, quantization=None),
            model=NS(model=NS(layers=[self.layer, self.other_layer])),
            token_to_kv_pool=object(),
        )
        self.parallel = NS(
            tp_size=2, attn_tp_size=2, moe_tp_size=2, pp_size=1,
            attn_dp_size=1, attn_cp_size=1, moe_ep_size=1,
        )
        self.disagg = NS(disaggregation_mode="null")
        self.arch = Mock(return_value=True)
        self.modules = {
            "torch": NS(bfloat16=BF16, float8_e5m2=E5M2),
            "sglang.srt.runtime_context": NS(
                get_parallel=lambda: self.parallel,
                get_disagg=lambda: self.disagg,
            ),
            "hcu_sglang.models.qwen.qsa_select": NS(_is_hcu_gfx936=self.arch),
        }

    def assert_selected_layer(self, expected, *, pool_ok=True):
        original_result = object()
        with patch.dict(sys.modules, self.modules):
            with patch.object(verify, "_matches_pool", return_value=pool_ok):
                with patch.object(verify, "_install_weight") as install:
                    self.assertIs(
                        verify.after_alloc_memory_pool(original_result, self.runner),
                        original_result,
                    )
        if expected:
            install.assert_called_once_with(self.layer)
        else:
            install.assert_not_called()

    def test_released_bf16_tp2_model_marks_only_qsa_layers(self):
        self.assert_selected_layer(True)

    def test_shared_qwen3_8_architecture_does_not_enable_optimization(self):
        config = self.runner.model_config.hf_config
        del config.text_config.source_model_type
        self.assert_selected_layer(False)

    def test_other_qwen4_variant_does_not_enable_optimization(self):
        self.runner.model_config.hf_config.text_config.num_experts_per_tok = 4
        self.assert_selected_layer(False)

    def test_mtp_worker_does_not_enable_target_optimization(self):
        self.runner.is_draft_worker = True
        self.assert_selected_layer(False)

    def test_quantized_checkpoint_does_not_enable_bf16_projection(self):
        self.runner.model_config.quantization = "compressed-tensors"
        self.assert_selected_layer(False)

    def test_attention_parallel_layout_must_be_tp2(self):
        self.parallel.attn_tp_size = 1
        self.assert_selected_layer(False)

    def test_disaggregation_does_not_enable_fused_cache_writes(self):
        self.disagg.disaggregation_mode = "decode"
        self.assert_selected_layer(False)

    def test_other_hardware_or_cache_layout_keeps_original_weights(self):
        self.arch.return_value = False
        self.assert_selected_layer(False)
        self.arch.return_value = True
        self.assert_selected_layer(False, pool_ok=False)


@unittest.skipUnless(find_spec("torch"), "PyTorch required for packed-weight alias validation")
class Qwen4VerifyPackedWeightTests(unittest.TestCase):
    def test_original_parameters_and_in_place_reload_alias_the_projection(self):
        import torch

        main = torch.nn.Parameter(
            torch.ones((4608, 2048), dtype=torch.bfloat16), requires_grad=False,
        )
        index = torch.nn.Parameter(
            torch.full((640, 2048), 2, dtype=torch.bfloat16), requires_grad=False,
        )
        main.weight_loader = object()
        index.weight_loader = object()
        class UnquantizedLinearMethod:
            pass

        method = UnquantizedLinearMethod()
        layer = NS(
            qkv_proj=NS(weight=main, bias=None, quant_method=method),
            indexer=NS(index_qk_proj=NS(weight=index, bias=None, quant_method=method)),
        )
        weight_loaders = main.weight_loader, index.weight_loader
        with patch.dict(sys.modules, {
            "sglang.srt.layers.quantization.unquant": NS(
                UnquantizedLinearMethod=UnquantizedLinearMethod,
            ),
        }):
            self.assertTrue(verify._install_weight(layer))
        packed = layer._hcu_qwen4_verify_weight

        self.assertIs(layer.qkv_proj.weight, main)
        self.assertIs(layer.indexer.index_qk_proj.weight, index)
        self.assertIs(layer.qkv_proj.weight.weight_loader, weight_loaders[0])
        self.assertIs(layer.indexer.index_qk_proj.weight.weight_loader, weight_loaders[1])
        self.assertEqual(tuple(packed.shape), (5248, 2048))
        self.assertTrue(packed.is_contiguous())
        self.assertFalse(packed.requires_grad)
        self.assertEqual(main.data_ptr(), packed.data_ptr())
        self.assertEqual(index.data_ptr(), packed[4608:].data_ptr())
        self.assertEqual(packed[0, 0].item(), 1.0)
        self.assertEqual(packed[-1, -1].item(), 2.0)

        with torch.no_grad():
            main[0, 0].copy_(torch.tensor(3, dtype=torch.bfloat16))
            index[-1, -1].copy_(torch.tensor(4, dtype=torch.bfloat16))
        self.assertEqual(packed[0, 0].item(), 3.0)
        self.assertEqual(packed[-1, -1].item(), 4.0)


if __name__ == "__main__":
    unittest.main()
