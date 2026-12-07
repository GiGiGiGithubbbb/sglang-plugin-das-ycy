import contextlib
import functools
import json
import logging
import os
from pathlib import Path
import time

import torch
import triton
import triton.language as tl

from hcu_sglang.utils.detection import get_gcn_arch


logger = logging.getLogger(__name__)
_BLOCK = 8192


@functools.lru_cache(maxsize=1)
@torch.compiler.disable
def _draft_rope_module():
    from sglang.kernels.jit.utils import load_jit

    source = (
        Path(__file__).parents[2]
        / "jit_overlay/csrc/elementwise/eagle_rotary.cuh"
    )
    return load_jit(
        "minimax_eagle_rotary_stack1_hcu",
        cuda_files=[str(source)],
        cuda_wrappers=[("run", "sglang::EagleRotaryEmbeddingKernel::run")],
        extra_include_paths=[
            str(Path(__file__).parents[2] / "jit_overlay/include")
        ],
    )


def _draft_rotary_embedding(
    positions, query, key, head_size, cos_sin_cache, is_neox
):
    _draft_rope_module().run(
        positions,
        query,
        key,
        head_size,
        cos_sin_cache,
        is_neox,
    )


def enabled():
    from sglang.srt.environ import envs

    return envs.SGLANG_OPT_USE_EAGLE3_LM_HEAD_TOP1.get()


def _accept_trace_dir():
    from sglang.srt.environ import envs

    return envs.SGLANG_MINIMAX_ACCEPT_TRACE_DIR.get()


def _accept_trace_full_draft_argmax():
    from sglang.srt.environ import envs

    return envs.SGLANG_MINIMAX_ACCEPT_TRACE_FULL_DRAFT_ARGMAX.get()


def _accept_trace_value(value):
    if value is None:
        return None
    return value.detach().to(device="cpu").tolist()


def _accept_trace_rank():
    try:
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized():
            return str(dist.get_rank())
    except (RuntimeError, ValueError):
        pass
    return os.environ.get("LOCAL_RANK", os.environ.get("RANK", "unknown"))


def _write_accept_trace(trace_dir, rank, payload, prefix="rank"):
    destination = Path(trace_dir)
    destination.mkdir(parents=True, exist_ok=True)
    output = destination / f"{prefix}-{rank}-pid-{os.getpid()}.jsonl"
    with output.open("a", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, separators=(",", ":"))
        handle.write("\n")


def around_run_eagle_verify(original, *args, **kwargs):
    result = original(*args, **kwargs)
    trace_dir = _accept_trace_dir()
    if not trace_dir:
        return result

    batch = kwargs.get("batch") or (args[0] if args else None)
    if batch is None:
        return result
    forward_mode = getattr(batch, "forward_mode", None)
    if forward_mode is not None and forward_mode.is_idle():
        return result
    spec_info = getattr(batch, "spec_info", None)
    logits_output = getattr(result, "logits_output", None)
    target_logits = getattr(logits_output, "next_token_logits", None)
    target_argmax = None
    if target_logits is not None:
        target_argmax = target_logits.argmax(dim=-1)
    rank = _accept_trace_rank()
    payload = {
        "time": time.time(),
        "pid": os.getpid(),
        "rank": rank,
        "draft_token": _accept_trace_value(getattr(spec_info, "draft_token", None)),
        "next_token_ids": _accept_trace_value(
            getattr(result, "next_token_ids", None)
        ),
        "target_argmax": _accept_trace_value(target_argmax),
        "accept_lens": _accept_trace_value(getattr(result, "accept_lens", None)),
        "accept_index": _accept_trace_value(getattr(result, "accept_index", None)),
        "seq_lens": _accept_trace_value(getattr(batch, "seq_lens", None)),
    }
    _write_accept_trace(trace_dir, rank, payload)
    return result


@triton.jit
def _partial_argmax(
    logits,
    partial_values,
    partial_indices,
    row_stride,
    vocab_size: tl.constexpr,
    num_splits: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    split = tl.program_id(1)
    offsets = split * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < vocab_size
    values = tl.load(
        logits + row * row_stride + offsets,
        mask=mask,
        other=-float("inf"),
    ).to(tl.float32)
    values = tl.where(values == values, values, -1e30)
    maximum = tl.max(values, axis=0)
    index = tl.argmax(values, axis=0)
    output = row * num_splits + split
    tl.store(partial_values + output, maximum)
    tl.store(partial_indices + output, split * BLOCK + index)


@triton.jit
def _finalize_argmax(
    partial_values,
    partial_indices,
    values,
    indices,
    num_splits: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    offsets = tl.arange(0, BLOCK)
    mask = offsets < num_splits
    candidates = tl.load(
        partial_values + row * num_splits + offsets,
        mask=mask,
        other=-float("inf"),
    )
    split = tl.argmax(candidates, axis=0)
    tl.store(values + row, tl.max(candidates, axis=0))
    tl.store(
        indices + row,
        tl.load(partial_indices + row * num_splits + split),
    )


@triton.jit
def _select_candidates(
    candidates,
    output_ids,
    row_stride,
    num_candidates: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offsets = tl.arange(0, BLOCK)
    mask = offsets < num_candidates
    base = candidates + row * row_stride
    values = tl.load(base + offsets * 2, mask=mask, other=-float("inf"))
    values = tl.where(values == values, values, -float("inf"))
    winner = tl.argmax(values, axis=0, tie_break_left=True)
    token_id = tl.load(base + winner * 2 + 1).to(tl.int64)
    tl.store(output_ids + row, token_id)


def top1_argmax(logits):
    batch_size, vocab_size = logits.shape
    values = torch.empty(
        (batch_size,), dtype=torch.float32, device=logits.device
    )
    indices = torch.empty(
        (batch_size,), dtype=torch.int32, device=logits.device
    )
    if batch_size == 0:
        return values, indices
    num_splits = triton.cdiv(vocab_size, _BLOCK)
    partial_values = torch.empty(
        (batch_size, num_splits), dtype=torch.float32, device=logits.device
    )
    partial_indices = torch.empty(
        (batch_size, num_splits), dtype=torch.int32, device=logits.device
    )
    _partial_argmax[(batch_size, num_splits)](
        logits,
        partial_values,
        partial_indices,
        logits.stride(0),
        vocab_size,
        num_splits,
        BLOCK=_BLOCK,
        num_warps=8,
    )
    _finalize_argmax[(batch_size,)](
        partial_values,
        partial_indices,
        values,
        indices,
        num_splits,
        BLOCK=triton.next_power_of_2(num_splits),
        num_warps=1,
    )
    return values, indices


def select_candidates(candidates):
    rows, num_candidates, _ = candidates.shape
    output = torch.empty(
        (rows, 1), dtype=torch.int64, device=candidates.device
    )
    if rows == 0:
        return output
    _select_candidates[(rows,)](
        candidates,
        output,
        candidates.stride(0),
        num_candidates,
        BLOCK=triton.next_power_of_2(num_candidates),
        num_warps=1,
    )
    return output


def quantize_weight(weight, chunk_rows=1024):
    fp8_dtype = torch.float8_e4m3fn
    quantized = torch.empty_like(weight, dtype=fp8_dtype)
    scales = torch.empty(
        (weight.shape[0], 1), dtype=torch.float32, device=weight.device
    )
    fp8_max = torch.finfo(fp8_dtype).max
    for start in range(0, weight.shape[0], chunk_rows):
        end = min(start + chunk_rows, weight.shape[0])
        chunk = weight[start:end]
        scale = chunk.abs().float().amax(dim=1).clamp_min_(1e-12) / fp8_max
        quantized[start:end].copy_(
            (chunk.float() / scale[:, None]).to(fp8_dtype)
        )
        scales[start:end, 0].copy_(scale)
    return quantized, scales


def local_top1(hidden_states, weight, weight_scale, valid_vocab_size):
    from sglang.srt.layers.quantization.fp8_utils import (
        apply_fp8_lightop_channelwise_linear,
    )

    logits = apply_fp8_lightop_channelwise_linear(
        hidden_states.contiguous(), weight, weight_scale
    )
    return top1_argmax(logits[:, :valid_vocab_size].contiguous())


def forward_top1(
    processor,
    input_ids,
    hidden_states,
    lm_head,
    logits_metadata,
    fp8_weight,
    weight_scale,
    aux_hidden_states,
):
    from hcu_sglang.prefill_output import LogitsProcessorOutput
    from sglang.srt.distributed import get_tp_group
    from sglang.srt.layers.dp_attention import dp_scatter
    from sglang.srt.layers.logits_processor import LogitsMetadata
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch

    if isinstance(logits_metadata, ForwardBatch):
        logits_metadata = LogitsMetadata.from_forward_batch(logits_metadata)
    if logits_metadata.extend_return_logprob:
        raise RuntimeError("FP8 draft Top-1 does not support input logprobs")
    if processor.final_logit_softcapping is not None:
        raise RuntimeError("FP8 draft Top-1 does not support logit softcapping")
    (
        pruned_states,
        pruned_states_before_norm,
        aux_pruned_states,
        sample_indices,
        _,
        _,
    ) = processor._get_pruned_states(
        hidden_states,
        None,
        aux_hidden_states,
        logits_metadata,
    )
    hidden_states_to_store = processor._get_hidden_states_to_store(
        hidden_states,
        None,
        aux_hidden_states,
        pruned_states,
        pruned_states_before_norm,
        aux_pruned_states,
        sample_indices,
        logits_metadata,
    )
    pruned_states, local_states = processor._gather_dp_attn_hidden_states(
        pruned_states, logits_metadata
    )
    shard = lm_head.shard_indices
    if shard.num_added_elements != 0:
        raise RuntimeError("FP8 draft Top-1 does not support added vocabulary")
    valid_vocab_size = shard.org_vocab_end_index - shard.org_vocab_start_index
    if pruned_states.numel() == 0:
        local_values = torch.empty(
            (0,), dtype=torch.float32, device=pruned_states.device
        )
        local_indices = torch.empty(
            (0,), dtype=torch.int32, device=pruned_states.device
        )
    else:
        local_values, local_indices = local_top1(
            pruned_states,
            fp8_weight,
            weight_scale,
            valid_vocab_size,
        )
    global_ids = local_indices.to(torch.float32).add_(
        shard.org_vocab_start_index
    )
    candidates = torch.stack((local_values, global_ids), dim=-1)
    if processor.do_tensor_parallel_all_gather:
        if processor.use_attn_tp_group:
            raise RuntimeError("FP8 draft Top-1 requires the model TP group")
        candidates = get_tp_group().all_gather(candidates, dim=-1)
        candidates = candidates.view(candidates.shape[0], -1, 2)
        global_top1 = select_candidates(candidates)
    else:
        global_top1 = global_ids.to(torch.int64).view(-1, 1).contiguous()
    if processor.do_tensor_parallel_all_gather_dp_attn:
        local_top1_ids = torch.empty(
            (local_states.shape[0], 1),
            dtype=torch.int64,
            device=global_top1.device,
        )
        dp_scatter(local_top1_ids, global_top1, logits_metadata)
    else:
        local_top1_ids = global_top1
    direct_logits = local_top1_ids.to(torch.float32)
    direct_logits._hcu_direct_top1 = local_top1_ids
    return LogitsProcessorOutput(
        next_token_logits=direct_logits,
        hidden_states=hidden_states_to_store,
        draft_topk_index=local_top1_ids,
        mm_input_embeds=logits_metadata.mm_input_embeds,
    )


def after_eagle_init(result, model, *args, **kwargs):
    model._hcu_fp8_lm_head_top1 = enabled() and get_gcn_arch().startswith(
        "gfx938"
    )
    if model._hcu_fp8_lm_head_top1:
        from hcu_sglang.layers.rotary import HcuRotaryFallback

        for layer in model.model.layers:
            rotary = layer.self_attn.rotary_emb
            rotary.cos_sin_cache = rotary.cos_sin_cache.to(dtype=rotary.dtype)
            rotary.use_fallback_kernel = True
            rotary.fallback_rotary_embedding = HcuRotaryFallback(
                _draft_rotary_embedding
            )
        model.register_buffer(
            "_hcu_fp8_lm_head_weight", None, persistent=False
        )
        model.register_buffer(
            "_hcu_fp8_lm_head_scale", None, persistent=False
        )
    return result


def after_load_weights(result, model, *args, **kwargs):
    if not getattr(model, "_hcu_fp8_lm_head_top1", False):
        return result
    if model._hcu_fp8_lm_head_weight is not None:
        return result
    from sglang.srt.runtime_context import get_spec

    spec = get_spec()
    if spec.speculative_eagle_topk not in (None, 1):
        raise RuntimeError("EAGLE3 draft Top-1 requires topk=1")
    if spec.speculative_use_rejection_sampling:
        raise RuntimeError("draft Top-1 is incompatible with rejection sampling")
    weight = getattr(model.lm_head, "weight", None)
    if weight is None or weight.dtype not in (torch.float16, torch.bfloat16):
        raise RuntimeError("draft Top-1 requires an FP16/BF16 LM head")
    if getattr(model.lm_head, "bias", None) is not None:
        raise RuntimeError("draft Top-1 does not support an LM-head bias")
    if model.lm_head.num_embeddings != model.lm_head.org_vocab_size:
        raise RuntimeError("draft Top-1 does not support added vocabulary")
    from sglang.srt.environ import envs

    if not envs.SGLANG_USE_LIGHTOP_CHANNEL_FP8.get():
        raise RuntimeError("SGLANG_USE_LIGHTOP_CHANNEL_FP8=1 is required")
    model._hcu_fp8_lm_head_weight, model._hcu_fp8_lm_head_scale = (
        quantize_weight(weight)
    )
    logger.info(
        "EAGLE3 draft LM head uses HCU per-channel FP8 GEMM + Top-1"
    )
    return result


@torch.no_grad()
def around_eagle_forward(
    original,
    model,
    input_ids,
    positions,
    forward_batch,
    input_embeds=None,
    get_embedding=False,
    pp_proxy_tensors=None,
):
    if not getattr(model, "_hcu_fp8_lm_head_top1", False):
        return original(
            model,
            input_ids,
            positions,
            forward_batch,
            input_embeds,
            get_embedding,
            pp_proxy_tensors,
        )
    hidden_states, aux_hidden_states = model.model(
        input_ids,
        positions,
        forward_batch,
        input_embeds,
        pp_proxy_tensors=pp_proxy_tensors,
    )
    if not model.pp_group.is_last_rank:
        return hidden_states
    if get_embedding:
        raise RuntimeError("EAGLE3 draft model does not expose embeddings")
    if model._hcu_fp8_lm_head_weight is None:
        raise RuntimeError("FP8 draft LM-head weights were not initialized")
    output = forward_top1(
        model.logits_processor,
        input_ids,
        hidden_states,
        model.lm_head,
        forward_batch,
        model._hcu_fp8_lm_head_weight,
        model._hcu_fp8_lm_head_scale,
        aux_hidden_states,
    )
    if _accept_trace_dir() and _accept_trace_full_draft_argmax():
        full_output = original(
            model,
            input_ids,
            positions,
            forward_batch,
            input_embeds,
            get_embedding,
            pp_proxy_tensors,
        )
        full_logits = getattr(full_output, "next_token_logits", None)
        _write_accept_trace(
            _accept_trace_dir(),
            _accept_trace_rank(),
            {
                "time": time.time(),
                "pid": os.getpid(),
                "direct_top1": _accept_trace_value(output.draft_topk_index),
                "full_top1": _accept_trace_value(
                    None if full_logits is None else full_logits.argmax(dim=-1)
                ),
                "input_ids": _accept_trace_value(input_ids),
            },
            prefix="draft",
        )
    return output


def around_draft_topk1_postprocess(
    original,
    next_token_logits,
    positions,
    draft_tokens=None,
    draft_token_column=0,
):
    direct = _direct_top1_ids(next_token_logits)
    if direct is None:
        return original(
            next_token_logits,
            positions,
            draft_tokens,
            draft_token_column,
        )
    topk_index = direct
    if draft_tokens is not None:
        draft_tokens[:, draft_token_column].copy_(topk_index[:, 0])
    topk_index._hcu_direct_top1 = True
    positions.add_(1)
    return torch.ones_like(topk_index, dtype=torch.float32), topk_index


def _direct_top1_ids(values):
    direct = getattr(values, "_hcu_direct_top1", None)
    if direct is not None:
        return direct.to(torch.int64)
    if (
        enabled()
        and values.ndim == 2
        and values.shape[-1] == 1
        and values.dtype == torch.float32
    ):
        return values.to(torch.int64)
    return None


def around_worker_renorm_draft_probs(
    original,
    next_token_logits,
    sampling_info,
    use_rejection_sampling,
):
    direct = _direct_top1_ids(next_token_logits)
    if direct is None:
        return original(
            next_token_logits,
            sampling_info,
            use_rejection_sampling,
        )
    if use_rejection_sampling:
        raise RuntimeError("direct draft Top-1 does not support rejection sampling")
    next_token_logits._hcu_direct_top1 = direct
    return next_token_logits


def around_worker_fast_topk(original, values, topk, dim):
    direct = _direct_top1_ids(values)
    if direct is None:
        return original(values, topk, dim)
    if topk != 1 or dim not in (-1, values.ndim - 1):
        raise RuntimeError("direct draft Top-1 requires topk=1 on the vocab axis")
    return torch.ones_like(direct, dtype=torch.float32), direct


def around_worker_argmax_only(original, next_token_logits):
    direct = _direct_top1_ids(next_token_logits)
    if direct is None:
        return original(next_token_logits)
    return torch.ones_like(direct, dtype=torch.float32), direct


def around_worker_draft_forward(original, worker, forward_batch):
    from sglang.srt.runtime_context import get_spec
    from sglang.srt.speculative import eagle_worker_v2 as eagle_worker

    if (
        not enabled()
        or worker.topk != 1
        or get_spec().speculative_use_rejection_sampling
        or worker.hot_token_id is not None
        or forward_batch.forward_mode.is_idle()
    ):
        return original(worker, forward_batch)

    spec_info = forward_batch.spec_info
    topk_index = spec_info.topk_index
    hidden_states = spec_info.hidden_states
    out_cache_loc = eagle_worker.per_step_draft_out_cache_loc(
        forward_batch.out_cache_loc,
        forward_batch.batch_size,
        worker.topk,
        worker.speculative_num_steps,
    )
    draft_tokens = torch.empty(
        (topk_index.shape[0], worker.speculative_num_steps),
        dtype=topk_index.dtype,
        device=topk_index.device,
    )
    draft_tokens[:, 0].copy_(topk_index[:, 0])

    with eagle_worker.IndexTopKShareState.mtp_iteration(
        forward_batch,
        enabled=worker.index_share_for_mtp_iteration,
        keep_carry_seed=worker.seed_dsa_topk_from_draft_extend,
    ):
        for step in range(worker.speculative_num_steps - 1):
            active_rows = topk_index.shape[0]
            forward_batch.input_ids = topk_index.flatten()
            forward_batch.out_cache_loc = out_cache_loc[step]
            spec_info.hidden_states = hidden_states
            manager = worker.draft_runner.canary_manager
            canary_ctx = (
                manager.with_active_single_forward_manager(step)
                if manager is not None
                else contextlib.nullcontext()
            )
            with (
                eagle_worker.forward_context(
                    eagle_worker.ForwardContext(
                        attn_backend=worker.draft_attn_backend.attn_backends[step]
                    )
                ),
                canary_ctx,
            ):
                logits_output = worker.draft_runner.forward(
                    forward_batch
                ).logits_output
            direct_top1 = logits_output.draft_topk_index
            if direct_top1 is None or direct_top1.shape[0] < active_rows:
                raise RuntimeError(
                    "MiniMax direct draft Top-1 did not return the active chain"
                )
            topk_index = direct_top1[:active_rows]
            draft_tokens[:, step + 1].copy_(topk_index[:, 0])
            forward_batch.positions.add_(1)
            hidden_states = logits_output.hidden_states
            if hidden_states is not None:
                if hidden_states.shape[0] < active_rows:
                    raise RuntimeError(
                        "MiniMax direct draft hidden states did not return the active chain"
                    )
                hidden_states = hidden_states[:active_rows]
            if worker.draft_runner.model_config.model_is_mrope:
                forward_batch.mrope_positions.add_(1)

    batch_size = draft_tokens.shape[0]
    return (
        worker._topk1_parents_prealloc[:batch_size],
        worker._topk1_score_indices_prealloc[:batch_size],
        draft_tokens,
        None,
    )


def around_draft_extend_graph_execute(
    original, runner, forward_batch, select_index
):
    if not enabled() or runner.eagle_worker.topk != 1:
        return original(runner, forward_batch, select_index)

    from types import SimpleNamespace

    from sglang.srt.layers.attention.base_attn_backend import SharedReadEnds
    from sglang.srt.model_executor.runner import _grouped_foreach_copy_
    from sglang.srt.speculative.draft_checkpoint import (
        refresh_track_indices,
        track_indices,
    )
    from sglang.srt.utils.device_timer import device_timer_ctx

    from hcu_sglang.prefill_output import LogitsProcessorOutput

    assert forward_batch.out_cache_loc is not None
    runner.deepep_adapter.replay()
    buffers = runner.buffers

    raw_bs = forward_batch.batch_size
    num_tokens = forward_batch.input_ids.shape[0]
    if runner.require_mlp_tp_gather:
        max_num_tokens = max(forward_batch.global_num_tokens_cpu)
        max_batch_size = (
            max_num_tokens // runner.captured_req_width
            if runner.model_runner.spec_algorithm.is_eagle()
            else max_num_tokens
        )
        bs = runner._pad_to_bucket(int(max_batch_size), runner.capture_bs)
    else:
        bs = runner._pad_to_bucket(raw_bs, runner.capture_bs)

    if bs * runner.captured_req_width != num_tokens:
        buffers.seq_lens.fill_(runner.seq_len_fill_value)
        buffers.out_cache_loc.zero_()
        buffers.positions.zero_()
        buffers.req_pool_indices.zero_()
        buffers.num_correct_drafts.fill_(runner.captured_req_width)
        buffers.num_accept_tokens.fill_(runner.captured_req_width)
        buffers.extend_seq_lens.fill_(runner.captured_req_width)

    copy_dsts = [
        buffers.input_ids[:num_tokens],
        buffers.seq_lens[:raw_bs],
        buffers.out_cache_loc[:num_tokens],
        buffers.positions[:num_tokens],
        buffers.req_pool_indices[:raw_bs],
    ]
    copy_srcs = [
        forward_batch.input_ids,
        forward_batch.seq_lens,
        forward_batch.out_cache_loc,
        forward_batch.positions,
        forward_batch.req_pool_indices,
    ]
    if runner.model_runner.model_config.model_is_mrope:
        if (
            bs * runner.captured_req_width != num_tokens
            or forward_batch.mrope_positions is None
        ):
            buffers.mrope_positions.zero_()
        if forward_batch.mrope_positions is not None:
            copy_dsts.append(buffers.mrope_positions[:, :num_tokens])
            copy_srcs.append(forward_batch.mrope_positions)
    if forward_batch.extend_seq_lens is not None:
        copy_dsts.append(buffers.extend_seq_lens[:raw_bs])
        copy_srcs.append(forward_batch.extend_seq_lens)
    else:
        buffers.extend_seq_lens[:raw_bs].fill_(runner.captured_req_width)
    if forward_batch.spec_info.num_correct_drafts is not None:
        copy_dsts.append(buffers.num_correct_drafts[:raw_bs])
        copy_srcs.append(forward_batch.spec_info.num_correct_drafts)
        copy_dsts.append(buffers.num_accept_tokens[:raw_bs])
        copy_srcs.append(forward_batch.spec_info.num_accept_tokens)
    copy_dsts.append(buffers.select_index[:raw_bs])
    copy_srcs.append(select_index)
    refresh_track_indices(
        buffers.mamba_track_indices,
        forward_batch.mamba_track_indices,
        raw_bs=raw_bs,
        bs=bs,
        copy_dsts=copy_dsts,
        copy_srcs=copy_srcs,
    )
    _grouped_foreach_copy_(copy_dsts, copy_srcs)

    if (
        buffers.hidden_states is not None
        and forward_batch.spec_info.hidden_states is not None
        and forward_batch.spec_info.hidden_states.shape[1]
        == buffers.hidden_states.shape[1]
    ):
        buffers.hidden_states[:num_tokens].copy_(
            forward_batch.spec_info.hidden_states
        )

    if runner.require_gathered_buffer:
        buffers.global_num_tokens_gpu.fill_(bs * runner.captured_req_width)
        buffers.global_num_tokens_for_logprob_gpu.fill_(bs)

    if forward_batch.seq_lens_cpu is not None:
        if bs != raw_bs:
            buffers.seq_lens_cpu.fill_(runner.seq_len_fill_value)
        buffers.seq_lens_cpu[:raw_bs].copy_(forward_batch.seq_lens_cpu)

    if forward_batch.extend_seq_lens_cpu is not None:
        runner.extend_seq_lens_cpu[:raw_bs] = forward_batch.extend_seq_lens_cpu
    else:
        runner.extend_seq_lens_cpu[:raw_bs] = [runner.captured_req_width] * raw_bs
    if bs > raw_bs:
        runner.extend_seq_lens_cpu[raw_bs:bs] = [runner.captured_req_width] * (
            bs - raw_bs
        )
    forward_batch.spec_info.extend_seq_lens_cpu = list(
        runner.extend_seq_lens_cpu[:bs]
    )
    forward_batch.spec_info.extend_seq_lens_tensor = buffers.extend_seq_lens[:bs]

    if bs != raw_bs:
        forward_batch.spec_info.positions = buffers.positions[:num_tokens]
        forward_batch.spec_info.num_correct_drafts = buffers.num_correct_drafts[:bs]
        forward_batch.spec_info.num_accept_tokens = buffers.num_accept_tokens[:bs]

    seq_lens_sum = forward_batch.seq_lens_sum
    if seq_lens_sum is not None:
        seq_lens_sum = seq_lens_sum + (bs - raw_bs) * runner.seq_len_fill_value
    fb_view = SimpleNamespace(
        batch_size=bs,
        forward_mode=runner.forward_mode,
        input_ids=getattr(forward_batch, "input_ids", None),
        req_pool_indices=buffers.req_pool_indices,
        seq_lens=buffers.seq_lens,
        seq_lens_sum=seq_lens_sum,
        seq_lens_cpu=(
            None if forward_batch.seq_lens_cpu is None else buffers.seq_lens_cpu
        ),
        encoder_lens=None,
        out_cache_loc=buffers.out_cache_loc[:num_tokens],
        out_cache_loc_virtual=forward_batch.out_cache_loc_virtual,
        kv_loc_plan=forward_batch.kv_loc_plan,
        kv_loc_cols=forward_batch.kv_loc_cols,
        out_cache_loc_dsv4=getattr(forward_batch, "out_cache_loc_dsv4", None),
        mamba_track_indices=track_indices(buffers.mamba_track_indices, bs),
        spec_info=forward_batch.spec_info,
    )
    runner.draft_extend_attn_backend.init_forward_metadata_out_graph(fb_view)

    runner.model_runner.shared_read_done_event = None
    shared_read_ends = runner.draft_extend_attn_backend.shared_read_ends(
        runner.forward_mode
    )
    if shared_read_ends is SharedReadEnds.PRE_REPLAY:
        runner._publish_read_done(in_graph=False)

    runner.raw_bs = raw_bs
    runner.bs = bs
    shape_key = runner._make_graph_key(bs)
    with device_timer_ctx(
        runner.model_runner.device_timer, "eagle_draft_extend"
    ):
        out = runner._replay_graph(shape_key, forward_batch)

    if shared_read_ends in (
        SharedReadEnds.IN_REPLAY,
        SharedReadEnds.POST_REPLAY,
    ):
        runner._publish_read_done(in_graph=False)

    direct_top1 = getattr(out, "draft_topk_index", None)
    if direct_top1 is None:
        raise RuntimeError(
            "MiniMax direct draft Top-1 was dropped by draft-extend graph replay"
        )
    return LogitsProcessorOutput(
        next_token_logits=None,
        hidden_states=out.hidden_states[:raw_bs].clone(),
        draft_topk_index=direct_top1[:raw_bs],
    )


def around_worker_draft_extend_decode(
    original, worker, batch, batch_result, *args, **kwargs
):
    from sglang.srt.runtime_context import get_spec
    from sglang.srt.speculative import eagle_worker_v2 as eagle_worker

    if (
        not enabled()
        or worker.topk != 1
        or get_spec().speculative_use_rejection_sampling
        or worker.hot_token_id is not None
    ):
        return original(worker, batch, batch_result, *args, **kwargs)

    kv_loc_plan = kwargs.get("kv_loc_plan")
    if batch_result.prepared_draft_extend_inputs is not None:
        num_correct_drafts, select_index, next_token_ids = (
            batch_result.prepared_draft_extend_inputs
        )
    elif batch_result.accept_lens.is_cuda:
        from sglang.kernels.ops.speculative.eagle import (
            prepare_draft_extend_inputs,
        )

        num_correct_drafts, select_index, next_token_ids = (
            prepare_draft_extend_inputs(
                batch_result.accept_lens,
                batch_result.next_token_ids,
                worker.speculative_num_draft_tokens,
            )
        )
    else:
        num_correct_drafts = batch_result.accept_lens - 1
        select_index = (
            torch.arange(
                0,
                len(batch.seq_lens) * worker.speculative_num_draft_tokens,
                worker.speculative_num_draft_tokens,
                device=worker.device,
            )
            + batch_result.accept_lens
            - 1
        )
        next_token_ids = batch_result.next_token_ids.to(torch.int64)

    target_hidden = batch_result.logits_output.hidden_states
    if target_hidden is not None:
        target_hidden = target_hidden.detach().contiguous().clone()
    draft_extend_input = eagle_worker.EagleDraftExtendInput(
        hidden_states=target_hidden,
        num_correct_drafts=num_correct_drafts,
        num_accept_tokens=batch_result.accept_lens,
        num_tokens_per_req=worker.speculative_num_draft_tokens,
        num_tokens_for_logprob_per_req=worker.speculative_num_draft_tokens,
    )
    if worker.plan_stream:
        worker.plan_stream.wait_stream(
            torch.get_device_module(worker.device).current_stream()
        )
    with worker.plan_stream_ctx:
        forward_batch = eagle_worker.prepare_for_draft_extend(
            draft_extend_input,
            batch,
            next_token_ids,
            worker.speculative_num_draft_tokens,
            worker.draft_runner,
            worker.cuda_graph_runner_for_draft_extend,
            return_hidden_states_before_norm=False,
            kv_loc_plan=kv_loc_plan,
        )
    if worker.plan_stream:
        torch.get_device_module(worker.device).current_stream().wait_stream(
            worker.plan_stream
        )

    can_run_decode_cuda_graph = (
        worker.cuda_graph_runner_for_draft_extend
        and worker.cuda_graph_runner_for_draft_extend.can_run_graph(forward_batch)
    )
    if worker.seed_dsa_topk_from_draft_extend and not can_run_decode_cuda_graph:
        forward_batch.spec_info.dsa_seed_topk_capture = (
            worker._get_dsa_extend_topk_buf(forward_batch.input_ids.shape[0])
        )

    canary_ctx = (
        eagle_worker.context_tuple(
            c.with_ops_outside_graph(
                single_forward_indices=[0],
                maybe_inaccurate_forward_batch=forward_batch,
            ),
            c.with_active_single_forward_manager(0),
        )
        if (c := worker.draft_runner.canary_manager) is not None
        else contextlib.nullcontext()
    )
    with canary_ctx:
        if can_run_decode_cuda_graph:
            draft_logits_output = worker.cuda_graph_runner_for_draft_extend.execute(
                forward_batch, select_index
            )
        else:
            draft_logits_output = worker.draft_runner.forward(
                forward_batch
            ).logits_output

    direct_top1 = draft_logits_output.draft_topk_index
    if direct_top1 is None:
        raise RuntimeError(
            "MiniMax direct draft Top-1 is unavailable at draft-extend exit"
        )

    dsa_seed_topk_indices = None
    if worker.seed_dsa_topk_from_draft_extend:
        if can_run_decode_cuda_graph:
            dsa_extend_topk_capture = (
                worker.cuda_graph_runner_for_draft_extend.buffers.dsa_seed_topk_capture
            )
        else:
            dsa_extend_topk_capture = (
                forward_batch.spec_info.dsa_seed_topk_capture
            )
        dsa_seed_topk_indices = dsa_extend_topk_capture[select_index]

    if not can_run_decode_cuda_graph:
        direct_top1 = direct_top1[select_index]
        if draft_logits_output.hidden_states is not None:
            draft_logits_output.hidden_states = draft_logits_output.hidden_states[
                select_index
            ]
    ret_topk_p = torch.ones_like(direct_top1, dtype=torch.float32)
    ret_hidden_states = draft_logits_output.hidden_states

    next_draft_input = batch_result.next_draft_input
    (
        next_draft_input.topk_p,
        next_draft_input.topk_index,
        next_draft_input.hidden_states,
    ) = (ret_topk_p, direct_top1, ret_hidden_states)
    next_draft_input.cuda_graph_compatible = not (
        worker.seed_dsa_topk_from_draft_extend
        and dsa_seed_topk_indices is None
    )
    if worker.seed_dsa_topk_from_draft_extend:
        next_draft_input.dsa_topk_indices = dsa_seed_topk_indices


def around_draft_oob_check(original, topk_index, min_value, max_value, message):
    if getattr(topk_index, "_hcu_direct_top1", False):
        max_value = max(max_value, 262144)
    return original(topk_index, min_value, max_value, message)


def register_hooks():
    from sglang.srt.models import llama_eagle3
    from sglang.srt.speculative import eagle_worker_common
    from sglang.srt.speculative import eagle_worker_v2
    from sglang.kernels.ops.speculative import topk1
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    del llama_eagle3
    del eagle_worker_common
    del eagle_worker_v2
    del topk1
    target = "sglang.srt.models.llama_eagle3.LlamaForCausalLMEagle3"
    HookRegistry.register(f"{target}.__init__", after_eagle_init, HookType.AFTER)
    HookRegistry.register(
        f"{target}.load_weights", after_load_weights, HookType.AFTER
    )
    HookRegistry.register(
        f"{target}.forward", around_eagle_forward, HookType.AROUND
    )
    HookRegistry.register(
        "sglang.kernels.ops.speculative.topk1.draft_topk1_postprocess",
        around_draft_topk1_postprocess,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.speculative.eagle_worker_v2.draft_topk1_postprocess",
        around_draft_topk1_postprocess,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.speculative.eagle_worker_v2.maybe_detect_oob",
        around_draft_oob_check,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.speculative.eagle_worker_v2.renorm_draft_probs",
        around_worker_renorm_draft_probs,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.speculative.eagle_worker_v2.fast_topk",
        around_worker_fast_topk,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.speculative.eagle_worker_v2.draft_topk1_argmax_only",
        around_worker_argmax_only,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.speculative.eagle_worker_v2.EagleDraftWorker.draft_forward",
        around_worker_draft_forward,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.speculative.eagle_draft_extend_cuda_graph_runner.EAGLEDraftExtendCudaGraphRunner.execute",
        around_draft_extend_graph_execute,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.speculative.eagle_worker_v2.EagleDraftWorker._draft_extend_for_decode",
        around_worker_draft_extend_decode,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.speculative.eagle_worker_common.run_eagle_verify",
        around_run_eagle_verify,
        HookType.AROUND,
    )
