# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import importlib.util
import sys
import unittest
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import torch

ROOT = Path(__file__).resolve().parents[2]
MOE = "hcu_sglang.layers.moe"


@contextmanager
def isolated_runtime():
    modules = {}

    def module(name, **attrs):
        mod = modules[name] = ModuleType(name)
        for key, value in attrs.items():
            setattr(mod, key, value)
        return mod

    module("sglang.srt.environ", envs=SimpleNamespace(SGLANG_HCU_DSV41_W4A8_HIPC_TUNING=Mock(get=lambda: False)))
    module("sglang.srt.layers.moe.token_dispatcher.deepep",
           DeepEPLLCombineInput=lambda *args: args, DeepEPNormalCombineInput=lambda *args: args)
    backend = module("deepgemm", m_grouped_w4a8_gemm_nt_masked_hipc=Mock(),
                     m_grouped_w4a8_gemm_nt_contiguous_hipc=Mock())
    current = module(MOE + ".deepep_current", use_groupgemm=True, _DEEPEP_LL_DISPATCH_USES_QUANT_TYPE=True,
                     record_combine_input_ready_event=Mock())
    module(MOE, deepep_current=current)
    module(MOE + ".dsv41_prefill_graph", reusable_masked_gate_workspace=lambda *args: nullcontext(None),
           reusable_contiguous_workspace=lambda *args: nullcontext(None))
    module(MOE + ".deepep_fp8", _ep_gather_with_optional_lightop=Mock(),
           _ep_scatter_with_optional_lightop=Mock(return_value=(Mock(), Mock())),
           copy_list_to_gpu_no_ce=lambda x: torch.tensor(x),
           get_offloader=lambda: SimpleNamespace(forbid_copy_engine_usage=True))
    activation = module("lightop.activation", fuse_silu_mul_quant=Mock(), fuse_silu_mul_quant_ep=Mock())
    lightop = module("lightop", fuse_situ_mul_quant_ep=Mock(), fuse_situ_mul_quant_contiguous=Mock())
    lightop.activation = activation
    spec = importlib.util.spec_from_file_location("hipc_under_test", ROOT / "hcu_sglang/layers/moe/deepep_w4a8.py")
    with patch.dict(sys.modules, modules):
        hipc = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(hipc)
        yield hipc, backend, lightop


class KimiK3ActivationRouting(unittest.TestCase):
    def test_dispatch_modes(self):
        for act in ("silu", "situ"):
            for masked in (False, True):
                with self.subTest(activation=act, masked=masked), isolated_runtime() as (hipc, backend, ops):
                    cfg = SimpleNamespace(activation=act, gemm1_alpha=4., gemm1_clamp_limit=25., swiglu_limit=None)
                    weights = torch.empty(2, 8, 4, dtype=torch.int8)
                    scales = torch.ones(2, 8, 1)
                    layer = SimpleNamespace(moe_runner_config=cfg, w13_weight=weights, w2_weight=weights,
                                            w13_weight_scale=scales, w2_weight_scale=scales, dispatcher=Mock())
                    dispatcher = Mock(quant_config={})
                    with patch.object(hipc, "_hcu_deepep_dispatcher", return_value=dispatcher):
                        hipc.configure_hipc(layer, masked=masked, contiguous=not masked)
                    self.assertEqual(layer._hcu_slimquant_w4a8_hipc, masked)
                    self.assertEqual(layer._hcu_slimquant_w4a8_contiguous_hipc, not masked)
                    mask = torch.tensor([2, 0], dtype=torch.int32)
                    if masked:
                        x = torch.ones(2, 4, 8, dtype=torch.int8)
                        op = ops.fuse_situ_mul_quant_ep if act == "situ" else ops.activation.fuse_silu_mul_quant_ep
                        token_scales = torch.ones(2, 4, 1)
                        op.return_value = (x, token_scales)
                        hipc.run_masked_moe_core(layer, (x, token_scales, None, None, mask, 6))
                        gemm = backend.m_grouped_w4a8_gemm_nt_masked_hipc
                        if act == "situ":
                            self.assertIs(op.call_args.args[1], mask)
                            self.assertEqual(op.call_args.args[2:], (4., 25.))
                            self.assertEqual(op.call_args.kwargs, {"expect_m": 4})
                        else:
                            self.assertIs(op.call_args.kwargs["tokens_per_expert"], mask)
                            self.assertEqual(op.call_args.kwargs["expect_m"], 4)
                    else:
                        x = torch.ones(2, 8, dtype=torch.int8)
                        op = ops.fuse_situ_mul_quant_contiguous if act == "situ" else ops.activation.fuse_silu_mul_quant
                        op.return_value = (x, scales)
                        hipc.run_contiguous_moe_core(layer, (x, scales, None, None, [256, 256]))
                        gemm = backend.m_grouped_w4a8_gemm_nt_contiguous_hipc
                        if act == "situ":
                            self.assertEqual(op.call_args.args[1:], (4., 25.))
                    op.assert_called_once()
                    self.assertIs(op.call_args.args[0], gemm.call_args_list[0].args[2])
                    self.assertIs(gemm.call_args_list[1].args[0][0], op.return_value[0])
                    self.assertIs(gemm.call_args_list[1].args[0][1], op.return_value[1])


if __name__ == "__main__":
    unittest.main()
