# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _silu_mul_post_quant_single_group_kernel(
    input_ptr,
    stride_input_0,
    stride_input_1,
    stride_input_2,
    output_ptr,
    stride_output_0,
    stride_output_1,
    stride_output_2,
    output_scale_ptr,
    stride_output_scale_0,
    stride_output_scale_1,
    stride_output_scale_2,
    masked_m_ptr,
    size_n,
    fp8_max,
    fp8_min,
    BLOCK_N: tl.constexpr,
    NUM_STAGE: tl.constexpr,
    SCALE_UE8M0: tl.constexpr,
    GEMM1_ALPHA: tl.constexpr,
    GEMM1_CLAMP_LIMIT: tl.constexpr,
):
    token_id = tl.program_id(0)
    expert_id = tl.program_id(1)
    block_num_per_expert = tl.num_programs(0)
    token_num_cur_expert = tl.load(masked_m_ptr + expert_id)

    stride_input_0 = tl.cast(stride_input_0, dtype=tl.int64)
    stride_output_0 = tl.cast(stride_output_0, dtype=tl.int64)
    stride_input_1 = tl.cast(stride_input_1, dtype=tl.int64)
    stride_output_1 = tl.cast(stride_output_1, dtype=tl.int64)

    offs_in_d = tl.arange(0, BLOCK_N)
    valid = offs_in_d < size_n
    input_ptr_offs = input_ptr + expert_id * stride_input_0 + offs_in_d
    output_ptr_offs = output_ptr + expert_id * stride_output_0 + offs_in_d

    for token_index in tl.range(
        token_id, token_num_cur_expert, block_num_per_expert, num_stages=NUM_STAGE
    ):
        gate = tl.load(
            input_ptr_offs + token_index * stride_input_1,
            mask=valid,
            other=0.0,
        ).to(tl.float32)
        up = tl.load(
            input_ptr_offs + token_index * stride_input_1 + size_n,
            mask=valid,
            other=0.0,
        ).to(tl.float32)
        if GEMM1_ALPHA > 0:
            gate = tl.minimum(gate, GEMM1_CLAMP_LIMIT)
            up = tl.clamp(up, -GEMM1_CLAMP_LIMIT, GEMM1_CLAMP_LIMIT)
            gate_up = gate * tl.sigmoid(gate * GEMM1_ALPHA) * (up + 1)
        else:
            gate_up = up * (gate / (1 + tl.exp(-gate)))

        absmax = tl.max(tl.abs(gate_up), axis=0)
        absmax = tl.maximum(absmax, 1e-10)
        output_s = absmax / fp8_max
        if SCALE_UE8M0:
            output_s = tl.exp2(tl.ceil(tl.log2(output_s)))

        output_q = tl.clamp(gate_up / output_s, fp8_min, fp8_max).to(
            output_ptr.dtype.element_ty
        )
        tl.store(
            output_ptr_offs + token_index * stride_output_1,
            output_q,
            mask=valid,
        )
        tl.store(
            output_scale_ptr
            + expert_id * stride_output_scale_0
            + token_index * stride_output_scale_1,
            output_s,
        )


def silu_mul_masked_channel_quant(
    input: torch.Tensor,
    masked_m: torch.Tensor,
    *,
    gemm1_alpha: float,
    gemm1_clamp_limit: float,
    scale_ue8m0: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    assert input.is_contiguous()
    assert input.dim() == 3
    num_groups, m, two_d = input.shape
    d = two_d // 2

    output = torch.empty(
        (num_groups, m, d), device=input.device, dtype=torch.float8_e4m3fn
    )
    output_scale = torch.empty(
        (num_groups, m, 1), device=input.device, dtype=torch.float32
    )

    finfo = torch.finfo(torch.float8_e4m3fn)
    expert_num = len(masked_m)
    block_num_per_expert = 64 if expert_num < 4 else 32

    _silu_mul_post_quant_single_group_kernel[(block_num_per_expert, expert_num)](
        input,
        *input.stride(),
        output,
        *output.stride(),
        output_scale,
        *output_scale.stride(),
        masked_m,
        d,
        finfo.max,
        finfo.min,
        BLOCK_N=triton.next_power_of_2(d),
        NUM_STAGE=6,
        num_warps=8,
        SCALE_UE8M0=scale_ue8m0,
        GEMM1_ALPHA=gemm1_alpha if gemm1_alpha is not None else 0.0,
        GEMM1_CLAMP_LIMIT=gemm1_clamp_limit if gemm1_clamp_limit is not None else 0.0,
    )
    return output, output_scale
