# Copyright 2023-2026 SGLang Team
# Licensed under the Apache License, Version 2.0

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import triton

from hcu_sglang.layers.moe import deepep_ep_kernels
from sglang.srt.layers.moe import MoeRunner, MoeRunnerBackend
from sglang.srt.layers.moe.moe_runner.base import PermuteMethodPool
from sglang.srt.layers.moe.moe_runner.deep_gemm import (
    DeepGemmMoeQuantInfo,
    DeepGemmRunnerInput,
    DeepGemmRunnerOutput,
)
from sglang.srt.utils import dispose_tensor
from sglang.srt.utils.offloader import get_offloader


@dataclass
class HcuDeepGemmMoeQuantInfo(DeepGemmMoeQuantInfo):
    logical_w13_shape: Optional[Tuple[int, ...]] = None
    logical_w2_shape: Optional[Tuple[int, ...]] = None
    hcu_packed: bool = True


def prepare_weights(layer, pack_fn) -> None:
    if getattr(layer, "_hcu_deepgemm_channel_fp8_packed", False):
        return
    logical_w13_shape = tuple(layer.w13_weight.shape)
    logical_w2_shape = tuple(layer.w2_weight.shape)
    with torch.no_grad():
        w13_packed = pack_fn(layer.w13_weight.data.contiguous())
        w2_packed = pack_fn(layer.w2_weight.data.contiguous())
    layer.w13_weight = torch.nn.Parameter(w13_packed, requires_grad=False)
    layer.w2_weight = torch.nn.Parameter(w2_packed, requires_grad=False)
    layer._hcu_deepgemm_logical_w13_shape = logical_w13_shape
    layer._hcu_deepgemm_logical_w2_shape = logical_w2_shape
    layer._hcu_deepgemm_channel_fp8_packed = True


def create_runner(quant_method, moe_runner_config) -> None:
    quant_method.moe_runner_config = moe_runner_config
    quant_method.runner = MoeRunner(MoeRunnerBackend.DEEP_GEMM, moe_runner_config)


def quant_info(layer) -> HcuDeepGemmMoeQuantInfo:
    if not getattr(layer, "_hcu_deepgemm_channel_fp8_packed", False):
        raise RuntimeError(
            "HCU DeepGEMM weights were not packed after checkpoint loading"
        )
    return HcuDeepGemmMoeQuantInfo(
        w13_weight=layer.w13_weight,
        w2_weight=layer.w2_weight,
        use_fp8=True,
        w13_scale=layer.w13_weight_scale,
        w2_scale=layer.w2_weight_scale,
        block_shape=None,
        logical_w13_shape=layer._hcu_deepgemm_logical_w13_shape,
        logical_w2_shape=layer._hcu_deepgemm_logical_w2_shape,
        hcu_packed=True,
    )


def _weight_scale(scale: Optional[torch.Tensor]) -> torch.Tensor:
    if scale is None:
        raise RuntimeError("HCU DeepGEMM requires FP8 weight scales")
    if scale.ndim == 3 and scale.shape[-1] == 1:
        scale = scale.squeeze(-1)
    return scale.to(dtype=torch.float32).contiguous()


def _problem_shape(info: HcuDeepGemmMoeQuantInfo) -> Tuple[int, int, int]:
    if info.logical_w13_shape is None or info.logical_w2_shape is None:
        raise RuntimeError("HCU DeepGEMM logical weight shapes are missing")
    experts, gateup_size, hidden_size = info.logical_w13_shape
    w2_experts, w2_hidden, intermediate_size = info.logical_w2_shape
    if experts != w2_experts or hidden_size != w2_hidden:
        raise RuntimeError(
            "HCU DeepGEMM logical weight shapes disagree: "
            f"w13={info.logical_w13_shape}, w2={info.logical_w2_shape}"
        )
    if gateup_size != 2 * intermediate_size:
        raise RuntimeError(
            "HCU DeepGEMM expects split gated [gate;up] weights, got "
            f"w13={info.logical_w13_shape}, w2={info.logical_w2_shape}"
        )
    return experts, gateup_size, hidden_size


def _run_masked(core, runner_input, info):
    import deepgemm

    from hcu_sglang.layers.moe.deepep_fp8 import _fused_silu_mul_quant_masked

    hidden_states = runner_input.hidden_states
    hidden_states_scale = runner_input.hidden_states_scale
    masked_m = runner_input.masked_m
    if hidden_states_scale is None or masked_m is None:
        raise RuntimeError(
            "HCU DeepGEMM low-latency path requires FP8 DeepEP activations and masked_m"
        )
    experts, gateup_size, hidden_size = _problem_shape(info)
    if hidden_states.ndim != 3 or hidden_states.shape[0] != experts:
        raise RuntimeError(
            f"HCU DeepGEMM low-latency activation shape mismatch: {tuple(hidden_states.shape)}"
        )
    capacity = hidden_states.shape[1]
    gateup_output = torch.empty(
        (experts, capacity, gateup_size),
        device=hidden_states.device,
        dtype=torch.bfloat16,
    )
    deepgemm.m_grouped_fp8_gemm_nt_masked(
        (hidden_states, hidden_states_scale),
        (info.w13_weight, _weight_scale(info.w13_scale)),
        gateup_output,
        masked_m,
        capacity,
    )
    dispose_tensor(hidden_states)
    dispose_tensor(hidden_states_scale)
    down_input, down_input_scale = _fused_silu_mul_quant_masked(
        gateup_output, masked_m, core.config
    )
    del gateup_output
    down_output = torch.empty(
        (experts, capacity, hidden_size),
        device=down_input.device,
        dtype=torch.bfloat16,
    )
    deepgemm.m_grouped_fp8_gemm_nt_masked(
        (down_input, down_input_scale),
        (info.w2_weight, _weight_scale(info.w2_scale)),
        down_output,
        masked_m,
        capacity,
    )
    return down_output


def _run_contiguous(core, runner_input, info):
    import deepgemm

    from hcu_sglang.layers.moe.deepep_fp8 import _fused_silu_mul_quant_contiguous

    hidden_states = runner_input.hidden_states
    hidden_states_scale = runner_input.hidden_states_scale
    m_indices = runner_input.m_indices
    if hidden_states_scale is None or m_indices is None:
        raise RuntimeError(
            "HCU DeepGEMM contiguous path requires FP8 activations, scales and m_indices"
        )
    _, gateup_size, hidden_size = _problem_shape(info)
    all_tokens = hidden_states.shape[0]
    gateup_output = torch.empty(
        (all_tokens, gateup_size),
        device=hidden_states.device,
        dtype=torch.bfloat16,
    )
    deepgemm.m_grouped_fp8_gemm_nt_contiguous(
        (hidden_states, hidden_states_scale),
        (info.w13_weight, _weight_scale(info.w13_scale)),
        gateup_output,
        m_indices,
    )
    dispose_tensor(hidden_states)
    dispose_tensor(hidden_states_scale)
    down_input, down_input_scale = _fused_silu_mul_quant_contiguous(
        gateup_output, core.config
    )
    del gateup_output
    down_output = torch.empty(
        (all_tokens, hidden_size),
        device=down_input.device,
        dtype=torch.bfloat16,
    )
    deepgemm.m_grouped_fp8_gemm_nt_contiguous(
        (down_input, down_input_scale),
        (info.w2_weight, _weight_scale(info.w2_scale)),
        down_output,
        m_indices,
    )
    return down_output


def around_core_run(original, core, runner_input, info, running_state, hooks=None):
    if not isinstance(info, HcuDeepGemmMoeQuantInfo):
        return original(core, runner_input, info, running_state, hooks)
    hidden_states = (
        _run_masked(core, runner_input, info)
        if runner_input.use_masked_gemm
        else _run_contiguous(core, runner_input, info)
    )
    return DeepGemmRunnerOutput(hidden_states=hidden_states)


def pre_permute_normal(dispatch_output, info, runner_config, running_state):
    from sglang.srt.layers.moe.moe_runner.deep_gemm import (
        DeepGemmRunnerInput,
        copy_list_to_gpu_no_ce,
    )

    hidden_states = dispatch_output.hidden_states
    hidden_states_scale = dispatch_output.hidden_states_scale
    topk_ids = dispatch_output.topk_ids
    topk_weights = dispatch_output.topk_weights
    counts = dispatch_output.num_recv_tokens_per_expert
    all_tokens = sum(counts)
    hidden_size = hidden_states.shape[1]
    running_state["all_tokens"] = all_tokens
    running_state["hidden_states_shape"] = hidden_states.shape
    running_state["hidden_states_device"] = hidden_states.device
    running_state["hidden_states_dtype"] = hidden_states.dtype
    running_state["topk_ids"] = topk_ids
    running_state["topk_weights"] = topk_weights
    input_tensor = torch.empty(
        (all_tokens, hidden_size),
        device=hidden_states.device,
        dtype=hidden_states.dtype,
    )
    input_tensor_scale = torch.empty(
        (all_tokens, 1), device=hidden_states.device, dtype=torch.float32
    )
    m_indices = torch.empty(
        all_tokens, device=hidden_states.device, dtype=torch.int32
    )
    output_index = torch.empty_like(topk_ids)
    if get_offloader().forbid_copy_engine_usage:
        counts_gpu = copy_list_to_gpu_no_ce(counts)
    else:
        counts_gpu = torch.tensor(
            counts, dtype=torch.int32, pin_memory=True, device="cpu"
        ).cuda(non_blocking=True)
    expert_start_loc = torch.empty_like(counts_gpu)
    deepep_ep_kernels.ep_scatter(
        hidden_states,
        hidden_states_scale,
        topk_ids,
        counts_gpu,
        counts_gpu,
        expert_start_loc,
        input_tensor,
        input_tensor_scale,
        m_indices,
        output_index,
        quant_block_size=hidden_size,
    )
    if deepep_ep_kernels.use_groupgemm:
        deepep_ep_kernels.fused_build_m_indices_kernel[(len(counts),)](
            topk_ids,
            counts_gpu,
            m_indices,
            topk_ids.numel(),
            E=len(counts),
            BLOCK=1024,
            BLOCK_E=triton.next_power_of_2(len(counts)),
        )
    dispose_tensor(hidden_states)
    if hidden_states_scale is not None:
        dispose_tensor(hidden_states_scale)
    running_state["output_index"] = output_index
    return DeepGemmRunnerInput(
        hidden_states=input_tensor,
        hidden_states_scale=input_tensor_scale,
        use_masked_gemm=False,
        m_indices=m_indices,
        activation_scale_block_size=hidden_size,
    )


def install_pre_permute() -> None:
    PermuteMethodPool._pre_permute_methods[("deepep_normal", "deep_gemm")] = (
        pre_permute_normal
    )
