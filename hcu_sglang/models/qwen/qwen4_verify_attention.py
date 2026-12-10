from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import logging

from hcu_sglang.models.qwen.qwen4_single_stream import _matches


logger = logging.getLogger(__name__)
_verify_attention_inputs = ContextVar("qwen4_verify_attention_inputs", default=None)
_verify_page_buffers = ContextVar("qwen4_verify_page_buffers", default=None)


@dataclass(frozen=True)
class VerifyPlan:
    weight: object
    width: int
    pool: object
    cos_sin: object
    q_norm: object
    k_norm: object
    index_q_norm: object
    index_k_norm: object
    state_slots: object
    group_slots: object
    write_slots: object
    key_ring: object
    rope_ring: object
    compressed_k: object
    page_table: object
    row_ids: object
    positions: object
    bounds: object
    key_cache: object
    value_cache: object
    main_page_inputs: tuple | None = None


@contextmanager
def verify_page_scope():
    token = _verify_page_buffers.set({})
    try:
        yield
    finally:
        _verify_page_buffers.reset(token)


def _weights(layer):
    qkvg = getattr(layer, "qkv_proj", None)
    index = getattr(getattr(layer, "indexer", None), "index_qk_proj", None)
    if qkvg is None or index is None or qkvg.bias is not None or index.bias is not None:
        return None
    return qkvg.weight, index.weight


def _install_weight(layer):
    import torch
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
    from hcu_sglang.kernels.attention.qwen4_qkvg_qsa import pack_qkvg_qsa_weights

    weights = _weights(layer)
    if weights is None:
        return False
    qkvg, index = weights
    if (type(layer.qkv_proj.quant_method) is not UnquantizedLinearMethod
            or type(layer.indexer.index_qk_proj.quant_method) is not UnquantizedLinearMethod
            or qkvg.shape != (4608, 2048) or index.shape != (640, 2048)
            or qkvg.dtype != torch.bfloat16 or index.dtype != qkvg.dtype
            or qkvg.device != index.device
            or not qkvg.is_contiguous() or not index.is_contiguous()):
        return False
    packed = pack_qkvg_qsa_weights(qkvg, index)
    qkvg.data, index.data = packed[:4608], packed[4608:]
    layer._hcu_qwen4_verify_weight = packed
    return True


def _storage(pool):
    return getattr(pool, "full_kv_pool", pool)


def _matches_pool(pool):
    import torch
    from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool

    storage = _storage(pool)
    return (type(storage) is MHATokenToKVPool and storage.kv_cache_layout == "nhd"
            and storage.page_size == 64 and storage.dtype == torch.float8_e5m2
            and not storage.is_quantized_kv_cache and storage.layer_transfer_counter is None
            and getattr(pool, "layer_transfer_counter", None) is None
            and getattr(pool, "qsa_compressed_page_size", None) == 16)


def after_alloc_memory_pool(result, runner, *args, **kwargs):
    config = runner.model_config
    if (runner.is_draft_worker or not _matches(config.hf_config)
            or getattr(getattr(runner, "server_args", None), "enable_lora", False)):
        return result
    import torch
    from sglang.srt.runtime_context import get_disagg, get_parallel
    from hcu_sglang.models.qwen.qsa_select import _is_hcu_gfx936
    from hcu_sglang.models.qwen.qwen4_ar_hc import _is_target_config, _supported_parallel

    if (not _is_target_config(config, torch.bfloat16) or not _supported_parallel(get_parallel())
            or get_disagg().disaggregation_mode != "null"
            or not _matches_pool(runner.token_to_kv_pool)):
        return result
    model = runner.model.model
    for layer in model.layers:
        weight = getattr(getattr(layer, "qkv_proj", None), "weight", None)
        if (getattr(layer, "is_qsa", False) and weight is not None and weight.is_cuda
                and _is_hcu_gfx936(weight) and _install_weight(layer)):
            model._hcu_qwen4_verify_share_pages = True
    return result


def _vector(tensor, shape, device, dtypes):
    return (tensor is not None and tensor.shape == shape and tensor.device == device
            and tensor.dtype in dtypes and tensor.is_contiguous())


def _plan(layer, positions, hidden_states, forward_batch):
    weight = getattr(layer, "_hcu_qwen4_verify_weight", None)
    if (weight is None or layer.alt_stream is not None
            or not forward_batch.forward_mode.is_target_verify()):
        return None
    import torch
    from sglang.srt.layers.attention.qsa.glue import (
        get_qsa_indexer_metadata, resolve_qsa_sparse_backend,
    )
    from sglang.srt.model_executor.forward_context import get_attn_backend
    from hcu_sglang.models.qwen.qsa_kv import resolve_paged_attention

    if torch.compiler.is_compiling() or not isinstance(hidden_states, torch.Tensor) or hidden_states.ndim != 2:
        return None
    rows, hidden = hidden_states.shape
    device = hidden_states.device
    spec = forward_batch.spec_info
    width = getattr(spec, "draft_token_num", 0)
    if (type(width) is not int or not 4 <= width <= 16 or getattr(spec, "topk", 0) != 1
            or not 0 < forward_batch.req_pool_indices.numel() <= 128
            or rows != forward_batch.req_pool_indices.numel() * width
            or hidden != 2048 or hidden_states.dtype != torch.bfloat16
            or device != weight.device or not hidden_states.is_contiguous()
            or positions.shape != (3, rows) or positions.dtype != torch.int64
            or positions.device != device or forward_batch.attn_cp_metadata is not None):
        return None
    weights = _weights(layer)
    if (weights is None or weights[0].data_ptr() != weight.data_ptr()
            or weights[1].data_ptr() != weight.data_ptr() + 4608 * 2048 * weight.element_size()):
        return None

    indexer = layer.indexer
    if ((layer.num_heads, layer.head_dim, layer.kv_size) != (8, 256, 256)
            or not layer.attn_output_gate
            or getattr(layer.attn, "k_scale_float", None) not in (None, 1.0)
            or getattr(layer.attn, "v_scale_float", None) not in (None, 1.0)
            or (indexer.index_n_heads, indexer.index_kv_heads, indexer.index_head_dim,
                indexer.token_topk, indexer.compress_ratio) != (4, 1, 128, 2048, 4)):
        return None
    rope = layer.rotary_emb
    cos_sin = rope.cos_sin_cache
    if (indexer.rotary_emb is not rope or rope.rotary_dim != 64 or not rope.is_neox_style
            or not getattr(rope, "mrope_interleaved", False)
            or getattr(rope, "mrope_interleaved_glm", False)
            or tuple(rope.mrope_section or ()) != (11, 11, 10)
            or cos_sin.ndim != 2
            or not _vector(cos_sin, (cos_sin.shape[0], 64), device, (torch.float32,))):
        return None
    norms = (layer.q_norm, layer.k_norm, indexer.q_layernorm, indexer.k_layernorm)
    if any(norm.variance_epsilon != 1e-6
           or not _vector(norm.weight, (size,), device, (torch.bfloat16, torch.float32))
           for norm, size in zip(norms, (256, 256, 128, 128))):
        return None

    backend = get_attn_backend()
    sparse = resolve_qsa_sparse_backend(backend)
    reuse = getattr(sparse, "should_reuse_mtp_sparse_indices", None)
    capture = getattr(sparse, "should_capture_mtp_sparse_indices", None)
    if reuse is None or capture is None or reuse(forward_batch) or capture(forward_batch):
        return None
    metadata = get_qsa_indexer_metadata(backend, layer.layer_id, forward_batch)
    if not metadata.is_cuda_graph or metadata.compress_member_rows is not None:
        return None
    pool = metadata.token_to_kv_pool
    ring = getattr(pool, "qsa_ring_size", 0)
    if (pool is not sparse.token_to_kv_pool or not _matches_pool(pool)
            or _storage(pool).alt_stream is not None
            or ring < width + 3 or ring & (ring - 1)
            or resolve_paged_attention(torch.float8_e5m2) is None):
        return None
    integer = (torch.int32, torch.int64)
    slots = (metadata.pending_ring_slots, metadata.graph_ring_group_locs,
             metadata.graph_write_locs, forward_batch.out_cache_loc)
    for tensor, shape in zip(slots, ((rows,), (rows, 4), (rows,), (rows,))):
        if not _vector(tensor, shape, device, integer):
            return None
    bounds, logical, row_ids = (metadata.sequence_lengths, metadata.decode_logical_positions,
                                metadata.token_to_batch_idx)
    if (not _vector(bounds, (rows,), device, (torch.int32,))
            or not _vector(row_ids, (rows,), device, (torch.int32,))
            or not _vector(logical, (rows,), device, integer)):
        return None
    page_table = metadata.graph_compressed_page_table
    if (page_table is None or page_table.ndim != 2 or not page_table.shape[1]
            or not _vector(page_table, (rows, page_table.shape[1]), device, (torch.int32,))):
        return None
    main_page_inputs = None
    if _verify_page_buffers.get() is not None:
        main_page_inputs = _main_page_inputs(sparse, metadata, row_ids, forward_batch)
    key_ring = pool.get_qsa_key_state_buffer(layer.layer_id)
    rope_ring = pool.qsa_rope_position_buffer
    compressed_k = pool.get_qsa_compressed_k_buffer(layer.layer_id)
    key_cache, value_cache = pool.get_kv_buffer(layer.layer_id)
    if (key_ring.shape[0] < ring or key_ring.shape[0] % ring
            or not _vector(key_ring, (key_ring.shape[0], 1, 128), device, (torch.bfloat16,))
            or not _vector(rope_ring, (key_ring.shape[0], 3), device, (torch.int64,))
            or compressed_k.shape[0] == 0 or compressed_k.shape[0] % 16
            or not _vector(compressed_k, (compressed_k.shape[0], 1, 128), device, (torch.bfloat16,))
            or key_cache.shape[0] == 0 or key_cache.shape[0] % 64
            or not all(_vector(x, (key_cache.shape[0], 1, 256), device, (torch.float8_e5m2,))
                       for x in (key_cache, value_cache))):
        return None
    return VerifyPlan(weight, width, pool, cos_sin, *(norm.weight for norm in norms),
                      *slots[:3], key_ring, rope_ring, compressed_k, page_table,
                      row_ids, logical, bounds, key_cache, value_cache, main_page_inputs)


def _main_page_inputs(sparse, metadata, row_ids, forward_batch):
    import torch

    attention_meta = sparse._resolve_metadata(forward_batch)
    attention_row_ids = attention_meta.token_to_batch_idx
    if (attention_meta.indexer_metadata is not metadata or not attention_meta.is_cuda_graph
            or not _vector(attention_row_ids, row_ids.shape, row_ids.device, (torch.int32,))
            or attention_row_ids.data_ptr() != row_ids.data_ptr()):
        return None
    row_requests = attention_meta.row_req_pool_indices
    if row_requests is None:
        row_requests = forward_batch.req_pool_indices
    table = sparse.req_to_token_pool.req_to_token
    if (not _vector(row_requests, row_ids.shape, row_ids.device, (torch.int32,))
            or table.ndim != 2 or not all(table.shape) or table.dtype != torch.int32
            or table.device != row_ids.device):
        return None
    return table, row_requests


def _main_pages(plan):
    scope = _verify_page_buffers.get()
    if scope is None or plan.main_page_inputs is None:
        return None, None
    table, requests = plan.main_page_inputs
    key = (id(table), id(requests))
    entry = scope.get(key)
    if entry is not None:
        return entry[2], None
    pages = (table.shape[1] + 63) // 64
    block_table = table.new_empty((plan.row_ids.shape[0], pages))
    scope[key] = (table, requests, block_table)
    return block_table, (table, requests, block_table)


def _run(layer, positions, hidden_states, forward_batch, plan):
    from sglang.kernels.ops.elementwise.elementwise import fused_sigmoid_mul
    from hcu_sglang.kernels.attention.qwen4_attention_prep import prepare_qwen4_verify
    from hcu_sglang.kernels.attention.qwen4_qkvg_qsa import project_qkvg_qsa_packed
    from hcu_sglang.kernels.attention.qwen4_qsa_selector import select_qwen4_qsa_tokens

    projected = project_qkvg_qsa_packed(hidden_states, plan.weight)
    prepared = prepare_qwen4_verify(
        projected, positions, plan.cos_sin, plan.q_norm, plan.k_norm, plan.index_q_norm,
        plan.index_k_norm, plan.state_slots, plan.group_slots, plan.write_slots, plan.key_ring,
        plan.rope_ring, plan.compressed_k, out_cache_loc=forward_batch.out_cache_loc,
        key_cache=plan.key_cache, value_cache=plan.value_cache, tokens_per_request=plan.width,
        ring_stride=plan.pool.qsa_ring_size,
    )
    block_table, page_writer = _main_pages(plan)
    selector_options = dict(deterministic=True, row_sequence_lengths=plan.bounds)
    if page_writer is not None:
        selector_options["main_page_metadata"] = page_writer
    indices = select_qwen4_qsa_tokens(
        prepared.index_query, plan.compressed_k.view(-1, 16, 1, 128), plan.page_table,
        plan.row_ids, plan.positions, plan.bounds, **selector_options,
    )
    token = _verify_attention_inputs.set((indices, block_table, plan.row_ids))
    try:
        output = layer.attn(prepared.query, None, None, forward_batch,
                            save_kv_cache=False, topk_indices=indices)
    finally:
        _verify_attention_inputs.reset(token)
    output = fused_sigmoid_mul(output, prepared.gate, inplace=True)
    output, _ = layer.o_proj(output)
    if not getattr(layer, "_hcu_qwen4_verify_logged", False):
        logger.info("Qwen4-35B fused VERIFY attention active on layer %s", layer.layer_id)
        layer._hcu_qwen4_verify_logged = True
    return output


def around_self_attention(original, layer, positions, hidden_states, forward_batch):
    plan = _plan(layer, positions, hidden_states, forward_batch)
    if plan is None:
        return original(layer, positions, hidden_states, forward_batch)
    return _run(layer, positions, hidden_states, forward_batch, plan)


def verify_attention_inputs(indices):
    inputs = _verify_attention_inputs.get()
    return inputs if inputs is not None and indices is not None and indices is inputs[0] else None


def already_masked(indices):
    return verify_attention_inputs(indices) is not None


def register_hooks():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(
        "sglang.srt.model_executor.model_runner.ModelRunner.alloc_memory_pool",
        after_alloc_memory_pool,
        HookType.AFTER,
    )
    HookRegistry.register(
        "sglang.srt.models.qwen4_exp.Qwen4ExpAttentionDecoderLayer.self_attention",
        around_self_attention,
        HookType.AROUND,
    )
