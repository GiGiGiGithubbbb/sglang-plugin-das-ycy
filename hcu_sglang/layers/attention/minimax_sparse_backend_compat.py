from __future__ import annotations

import copy
from dataclasses import replace

import torch


def after_minimax_hybrid_init(
    result, backend, dense_backend, sparse_backend, sparse_layer_ids
):
    dense_kv_pool = getattr(dense_backend, "token_to_kv_pool", None)
    sparse_kv_pool = sparse_backend.token_to_kv_pool
    if dense_kv_pool is not None and dense_kv_pool is not sparse_kv_pool:
        raise RuntimeError(
            "MiniMax dense and sparse attention backends must share the same "
            "token_to_kv_pool"
        )
    backend.token_to_kv_pool = sparse_kv_pool
    backend.req_to_token_pool = getattr(dense_backend, "req_to_token_pool", None)
    return result


def around_minimax_sparse_forward_extend(
    original,
    backend,
    q,
    k,
    v,
    layer,
    forward_batch,
    save_kv_cache=True,
    *,
    idx_q,
    idx_k,
    idx_v,
):
    from sglang.srt.environ import envs

    cp_active = getattr(forward_batch, "attn_cp_metadata", None) is not None
    if not cp_active:
        return original(
            backend,
            q,
            k,
            v,
            layer,
            forward_batch,
            save_kv_cache,
            idx_q=idx_q,
            idx_k=idx_k,
            idx_v=idx_v,
        )
    if not envs.SGLANG_OPT_USE_MINIMAX_QUERY_SHARDED_CP.get():
        raise RuntimeError(
            "MiniMax prefill CP requires SGLANG_OPT_USE_MINIMAX_QUERY_SHARDED_CP=1"
        )
    from sglang.srt.layers.cp.base import get_cp_strategy

    strategy = get_cp_strategy()
    if strategy is None or strategy.name != "zigzag":
        raise RuntimeError("MiniMax query-sharded CP requires the zigzag strategy")
    if idx_k is None or (idx_v is not None and idx_k is None):
        raise RuntimeError("MiniMax query-sharded CP requires index K")
    parts = [k, v, idx_k]
    if idx_v is not None:
        parts.append(idx_v)
    if len({part.dtype for part in parts}) != 1:
        raise RuntimeError(
            "MiniMax query-sharded CP requires Main/Index payloads to share a dtype"
        )
    local_rows = int(k.shape[0])
    if any(int(part.shape[0]) != local_rows for part in parts):
        raise RuntimeError("MiniMax query-sharded CP payload row counts differ")
    shapes = [tuple(part.shape[1:]) for part in parts]
    flats = [part.flatten(1) for part in parts]
    widths = [flat.shape[1] for flat in flats]
    packed_full = strategy.gather_kv_cache(
        torch.cat(flats, dim=1), forward_batch, torch.cuda.current_stream()
    )
    full_rows = int(packed_full.shape[0])
    restored = []
    offset = 0
    for width, shape in zip(widths, shapes):
        restored.append(
            packed_full[:, offset : offset + width].view(full_rows, *shape)
        )
        offset += width
    full_k, full_v, full_idx_k = restored[:3]
    full_idx_v = restored[3] if idx_v is not None else None
    cp_meta = forward_batch.attn_cp_metadata
    cp_batch = copy.copy(forward_batch)
    cp_batch.extend_seq_lens = torch.cat(
        [cp_meta.actual_seq_q_prev_tensor, cp_meta.actual_seq_q_next_tensor]
    )
    cp_batch.extend_seq_lens_cpu = (
        cp_meta.actual_seq_q_prev_list + cp_meta.actual_seq_q_next_list
    )
    cp_batch.seq_lens = torch.cat(
        [cp_meta.kv_len_prev_tensor, cp_meta.kv_len_next_tensor]
    )
    cp_batch.seq_lens_cpu = cp_meta.kv_len_prev_list + cp_meta.kv_len_next_list
    cp_batch.extend_prefix_lens = cp_batch.seq_lens - cp_batch.extend_seq_lens
    cp_batch.req_pool_indices = torch.cat(
        [forward_batch.req_pool_indices, forward_batch.req_pool_indices]
    )
    cp_batch.attn_cp_metadata = None
    return original(
        backend,
        q,
        full_k,
        full_v,
        layer,
        cp_batch,
        save_kv_cache,
        idx_q=idx_q,
        idx_k=full_idx_k,
        idx_v=full_idx_v,
    )


def _prepare_idle_spec_kv_fallback(forward_batch):
    mode = getattr(forward_batch, "forward_mode", None)
    spec_info = getattr(forward_batch, "spec_info", None)
    if (
        mode is None
        or not getattr(mode, "is_idle", lambda: False)()
        or spec_info is None
    ):
        return
    if not hasattr(spec_info, "kv_indptr"):
        spec_info.kv_indptr = None
    if not hasattr(spec_info, "kv_indices"):
        spec_info.kv_indices = None


def _sync_draft_window_metadata(backend, forward_batch):
    mode = getattr(forward_batch, "forward_mode", None)
    spec_info = getattr(forward_batch, "spec_info", None)
    metadata = getattr(backend, "forward_metadata", None)
    if (
        getattr(backend, "is_draft_runner", False)
        and getattr(backend, "sliding_window_size", None) not in (None, 0)
        and mode is not None
        and getattr(mode, "is_decode_or_idle", lambda: False)()
        and spec_info is not None
        and getattr(spec_info, "kv_indptr", None) is not None
        and getattr(spec_info, "kv_indices", None) is not None
        and metadata is not None
        and metadata.window_kv_indices is None
    ):
        metadata.window_kv_indptr = metadata.kv_indptr
        metadata.window_kv_indices = metadata.kv_indices
        metadata.window_num_kv_splits = metadata.num_kv_splits


def _sync_draft_extend_graph_metadata(backend, forward_batch):
    mode = getattr(forward_batch, "forward_mode", None)
    if (
        not getattr(backend, "is_draft_runner", False)
        or getattr(backend, "sliding_window_size", None) in (None, 0)
        or mode is None
        or not getattr(mode, "is_draft_extend_v2", lambda: False)()
    ):
        return
    metadata = getattr(backend, "forward_metadata", None)
    if metadata is None or metadata.window_kv_indices is not None:
        return
    if backend.window_kv_indptr is None or backend.cuda_graph_window_kv_indices is None:
        raise RuntimeError("MiniMax draft-extend window buffers were not initialized")
    from sglang.srt.layers.attention.triton_backend import update_sliding_window_buffer

    bs = forward_batch.batch_size
    seq_lens = forward_batch.seq_lens[:bs]
    spec_info = getattr(forward_batch, "spec_info", None)
    extend_seq_lens = getattr(spec_info, "extend_seq_lens_tensor", None)
    if extend_seq_lens is None:
        extend_seq_lens = torch.zeros(
            bs, dtype=torch.int32, device=forward_batch.seq_lens.device
        )
    else:
        extend_seq_lens = extend_seq_lens[:bs].to(torch.int32)
    prefix_lens = torch.clamp(seq_lens - extend_seq_lens, min=0)
    window_indptr, window_indices, _, window_offsets = update_sliding_window_buffer(
        backend.window_kv_indptr,
        backend.kv_index_translator,
        forward_batch.kv_loc_plan,
        forward_batch.req_pool_indices,
        backend.sliding_window_size,
        prefix_lens,
        bs,
        token_to_kv_pool=backend.token_to_kv_pool,
        window_kv_indices=backend.cuda_graph_window_kv_indices,
    )
    backend.cuda_graph_window_kv_offsets[:bs].copy_(window_offsets[:bs])
    metadata.window_kv_indptr = window_indptr
    metadata.window_kv_indices = window_indices
    metadata.window_kv_offsets = backend.cuda_graph_window_kv_offsets[:bs]


def around_triton_init_forward_metadata(original, self, forward_batch, *args, **kwargs):
    _prepare_idle_spec_kv_fallback(forward_batch)
    result = original(self, forward_batch, *args, **kwargs)
    _sync_draft_window_metadata(self, forward_batch)
    return result


def around_triton_init_forward_metadata_out_graph(
    original, self, forward_batch, *args, **kwargs
):
    _prepare_idle_spec_kv_fallback(forward_batch)
    result = original(self, forward_batch, *args, **kwargs)
    _sync_draft_window_metadata(self, forward_batch)
    _sync_draft_extend_graph_metadata(self, forward_batch)
    return result


def after_triton_multistep_init(
    result, backend, model_runner, topk, speculative_num_steps
):
    architectures = getattr(
        getattr(model_runner.model_config, "hf_config", None), "architectures", []
    ) or []
    window_size = getattr(backend.attn_backends[0], "sliding_window_size", None)
    backend._hcu_m3_draft_compat = bool(
        "LlamaForCausalLMEagle3" in architectures
        and topk == 1
        and window_size is not None
        and window_size > speculative_num_steps
    )
    backend._hcu_m3_draft_window_size = window_size
    backend._hcu_m3_model_runner = model_runner
    return result


def around_triton_multistep_init_forward_metadata(original, backend, forward_batch):
    if not getattr(backend, "_hcu_m3_draft_compat", False):
        return original(backend, forward_batch)
    plan_batch = forward_batch
    if forward_batch.global_num_tokens_cpu is not None:
        plan_batch = replace(forward_batch)
        if forward_batch.spec_info is not None:
            plan_batch.spec_info = replace(forward_batch.spec_info)
        if forward_batch.lora_ids is not None:
            plan_batch.lora_ids = list(forward_batch.lora_ids)
        plan_batch.sampling_info = None
        plan_batch.tbo_children = None
        if plan_batch.input_ids is None:
            plan_batch.input_ids = plan_batch.req_pool_indices.new_empty(
                (0,), dtype=torch.int64
            )
        raw_bs = forward_batch.batch_size
        full_out_cache_loc = forward_batch.out_cache_loc
        if full_out_cache_loc is not None:
            expected = raw_bs * backend.topk * backend.speculative_num_steps
            if full_out_cache_loc.shape[0] == expected:
                plan_batch.out_cache_loc = (
                    full_out_cache_loc.view(
                        raw_bs, backend.topk, backend.speculative_num_steps
                    )
                    .permute(2, 0, 1)
                    .reshape(backend.speculative_num_steps, -1)[0]
                )
        plan_batch.prepare_mlp_sync_batch(backend._hcu_m3_model_runner)
    return original(backend, plan_batch)


def around_triton_multistep_common_template(
    original, backend, forward_batch, kv_indices_buffer, call_fn
):
    if not getattr(backend, "_hcu_m3_draft_compat", False):
        return original(backend, forward_batch, kv_indices_buffer, call_fn)
    if kv_indices_buffer is None:
        kv_indices_buffer = backend.cuda_graph_kv_indices

    from hcu_sglang.layers.attention.minimax_draft_window import (
        generate_draft_decode_kv_indices_windowed_topk1,
    )
    from sglang.srt.speculative.spec_utils import draft_kv_indices_used_len
    from sglang.srt.utils import next_power_of_2

    num_seqs = forward_batch.batch_size
    bs = backend.topk * num_seqs
    seq_lens_sum = forward_batch.seq_lens_sum
    if seq_lens_sum is None:
        seq_lens_sum = num_seqs * backend.max_context_len
    src = backend.kv_index_translator.read_source(
        forward_batch.kv_loc_plan,
        req_pool_indices=forward_batch.req_pool_indices,
        bs=num_seqs,
    )
    generate_draft_decode_kv_indices_windowed_topk1[
        (backend.speculative_num_steps, num_seqs)
    ](
        src.row_ids,
        src.ids,
        forward_batch.seq_lens,
        kv_indices_buffer,
        backend.kv_indptr,
        src.row_stride,
        kv_indices_buffer.shape[1],
        backend.kv_indptr.shape[1],
        next_power_of_2(num_seqs),
        next_power_of_2(backend.speculative_num_steps),
        backend._hcu_m3_draft_window_size,
        backend.page_size,
        ENTRY_PAGE_SIZE=src.entry_page_size,
        v2p=src.v2p,
        TRANSLATE=src.v2p is not None,
    )

    if call_fn is None:
        return
    for i in range(backend.speculative_num_steps - 1):
        forward_batch.spec_info.kv_indptr = backend.kv_indptr[i, : bs + 1]
        forward_batch.spec_info.kv_indices = kv_indices_buffer[i][
            : draft_kv_indices_used_len(
                seq_lens_sum, backend.topk, bs, i + 1
            )
        ]
        call_fn(i, forward_batch)


def register_hooks() -> None:
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(
        "sglang.srt.layers.attention.triton_backend.TritonAttnBackend.init_forward_metadata",
        around_triton_init_forward_metadata,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.layers.attention.minimax_sparse_backend.MiniMaxHybridAttnBackend.__init__",
        after_minimax_hybrid_init,
        HookType.AFTER,
    )
    HookRegistry.register(
        "sglang.srt.layers.attention.minimax_sparse_backend.MiniMaxSparseAttnBackend.forward_extend",
        around_minimax_sparse_forward_extend,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.layers.attention.triton_backend.TritonAttnBackend.init_forward_metadata_out_graph",
        around_triton_init_forward_metadata_out_graph,
        HookType.AROUND,
    )
    target = "sglang.srt.layers.attention.triton_backend.TritonMultiStepDraftBackend"
    HookRegistry.register(f"{target}.__init__", after_triton_multistep_init, HookType.AFTER)
    HookRegistry.register(
        f"{target}.init_forward_metadata",
        around_triton_multistep_init_forward_metadata,
        HookType.AROUND,
    )
    HookRegistry.register(
        f"{target}.common_template",
        around_triton_multistep_common_template,
        HookType.AROUND,
    )
