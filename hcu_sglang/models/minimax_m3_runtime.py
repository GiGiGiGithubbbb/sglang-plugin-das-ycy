from __future__ import annotations

import logging
from typing import Iterable

import torch

from hcu_sglang.utils.detection import is_hcu


logger = logging.getLogger(__name__)

_FP8_KV_DTYPES = (
    torch.float8_e4m3fn,
    torch.float8_e5m2,
    torch.float8_e4m3fnuz,
)


def _without_bf16_main_kv_scales(
    args,
    kwargs,
    *,
    k_cache_index: int,
    k_scale_index: int,
    v_scale_index: int,
):
    k_cache = (
        args[k_cache_index]
        if len(args) > k_cache_index
        else kwargs.get("k_cache")
    )
    if k_cache is None or k_cache.dtype in _FP8_KV_DTYPES:
        return args, kwargs

    args = list(args)
    kwargs = dict(kwargs)
    for name, index in (("k_scale", k_scale_index), ("v_scale", v_scale_index)):
        if len(args) > index:
            args[index] = None
        elif name in kwargs:
            kwargs[name] = None
    return tuple(args), kwargs


def around_minimax_sparse_prefill(original, *args, **kwargs):
    if is_hcu():
        args, kwargs = _without_bf16_main_kv_scales(
            args,
            kwargs,
            k_cache_index=1,
            k_scale_index=30,
            v_scale_index=31,
        )
    return original(*args, **kwargs)


def around_minimax_sparse_decode(original, *args, **kwargs):
    if is_hcu():
        args, kwargs = _without_bf16_main_kv_scales(
            args,
            kwargs,
            k_cache_index=2,
            k_scale_index=27,
            v_scale_index=28,
        )
    return original(*args, **kwargs)


def around_minimax_hybrid_attention(
    original,
    backend,
    q,
    k,
    v,
    layer,
    *args,
    **kwargs,
):
    if not is_hcu() or layer.layer_id in backend.sparse_layer_ids:
        return original(backend, q, k, v, layer, *args, **kwargs)

    token_to_kv_pool = getattr(backend, "token_to_kv_pool", None)
    if token_to_kv_pool is None:
        token_to_kv_pool = backend.sparse.token_to_kv_pool
    if token_to_kv_pool.get_key_buffer(layer.layer_id).dtype in _FP8_KV_DTYPES:
        return original(backend, q, k, v, layer, *args, **kwargs)

    names = ("k_scale", "v_scale", "k_scale_float", "v_scale_float")
    scales = tuple(getattr(layer, name) for name in names)
    try:
        for name in names:
            setattr(layer, name, None)
        return original(backend, q, k, v, layer, *args, **kwargs)
    finally:
        for name, scale in zip(names, scales):
            setattr(layer, name, scale)


def around_load_weights(original, model, weights: Iterable[tuple[str, torch.Tensor]]):
    if not is_hcu():
        return original(model, weights)

    from sglang.srt.model_loader.weight_utils import (
        default_weight_loader,
        maybe_remap_kv_scale_name,
    )

    params_dict = dict(model.named_parameters())
    start_layer = model.start_layer
    end_layer = model.end_layer
    loaded_scales: set[str] = set()

    def load_stream():
        for name, loaded_weight in weights:
            local_name = (
                name[len("language_model.") :]
                if name.startswith("language_model.")
                else name
            )
            if local_name.endswith((".k_scale", ".v_scale")):
                parts = local_name.split(".")
                try:
                    layer_id = int(parts[parts.index("layers") + 1])
                except (ValueError, IndexError):
                    layer_id = None
                if layer_id is not None and start_layer <= layer_id < end_layer:
                    remapped = maybe_remap_kv_scale_name(local_name, params_dict)
                    if remapped is None or remapped not in params_dict:
                        raise RuntimeError(
                            f"MiniMax-M3 KV scale {local_name!r} has no target parameter"
                        )
                    param = params_dict[remapped]
                    weight_loader = getattr(
                        param, "weight_loader", default_weight_loader
                    )
                    weight_loader(param, loaded_weight)
                    loaded_scales.add(remapped)
                    continue
            yield name, loaded_weight

    result = original(model, load_stream())
    expected = 2 * (end_layer - start_layer)
    if len(loaded_scales) != expected:
        raise RuntimeError(
            "MiniMax-M3 embedded FP8 KV scales are incomplete: "
            f"loaded {len(loaded_scales)}/{expected} parameters"
        )
    model._hcu_m3_embedded_kv_scales = True
    logger.info(
        "Loaded embedded MiniMax-M3 FP8 KV scales for %d attention layers",
        expected // 2,
    )
    return result


def around_load_kv_cache_scales(
    original, *, model, kv_cache_dtype: str, **kwargs
):
    if not (
        is_hcu()
        and kv_cache_dtype == "fp8_e4m3"
        and getattr(model, "_hcu_m3_embedded_kv_scales", False)
    ):
        return original(model=model, kv_cache_dtype=kv_cache_dtype, **kwargs)

    candidates = [
        module
        for module in model.modules()
        if hasattr(module, "k_scale_float") and hasattr(module, "v_scale_float")
    ]
    embedded = [
        (float(module.k_scale_float), float(module.v_scale_float))
        for module in candidates
        if module.k_scale_float is not None and module.v_scale_float is not None
    ]
    if len(embedded) != len(candidates) or not embedded:
        raise RuntimeError(
            "MiniMax-M3 FP8 KV scales were loaded but not materialized on every "
            f"attention layer: {len(embedded)}/{len(candidates)}"
        )
    values = [value for pair in embedded for value in pair]
    logger.info(
        "Using embedded per-layer FP8 KV cache scales for %d attention layers "
        "(range %.9g..%.9g); implicit scale=1.0 fallback is not active.",
        len(embedded),
        min(values),
        max(values),
    )


def around_set_eagle3_layers_to_capture(original, model, layer_ids=None):
    if not is_hcu() or layer_ids is not None:
        return original(model, layer_ids)
    if not model.pp_group.is_last_rank:
        return
    model.capture_aux_hidden_states = True
    num_layers = model.config.text_config.num_hidden_layers
    model.model.layers_to_capture = [2, num_layers // 2, num_layers - 3]
    for layer_id in model.model.layers_to_capture:
        if 0 <= layer_id < len(model.model.layers):
            setattr(model.model.layers[layer_id], "_is_layer_to_capture", True)
    logger.info(
        "MiniMax-M3 EAGLE3 capture entries use stack1 target-entry contract: %s",
        model.model.layers_to_capture,
    )


def register_hooks() -> None:
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(
        "sglang.srt.models.minimax_m3.MiniMaxM3SparseForCausalLM.load_weights",
        around_load_weights,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.models.minimax_m3_vl.MiniMaxM3SparseForConditionalGeneration.load_weights",
        around_load_weights,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.model_executor.model_runner_components.load_model_utils.load_kv_cache_scales",
        around_load_kv_cache_scales,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.models.minimax_m3_vl.MiniMaxM3SparseForConditionalGeneration.set_eagle3_layers_to_capture",
        around_set_eagle3_layers_to_capture,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.layers.attention.minimax_sparse_ops.minimax_sparse.minimax_sparse_prefill",
        around_minimax_sparse_prefill,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.layers.attention.minimax_sparse_ops.minimax_sparse.minimax_sparse_decode",
        around_minimax_sparse_decode,
        HookType.AROUND,
    )
    for target in (
        "sglang.srt.layers.attention.minimax_sparse_backend.MiniMaxHybridAttnBackend.forward",
        "sglang.srt.layers.attention.minimax_sparse_backend.MiniMaxHybridAttnBackend.forward_extend",
        "sglang.srt.layers.attention.minimax_sparse_backend.MiniMaxHybridAttnBackend.forward_decode",
    ):
        HookRegistry.register(target, around_minimax_hybrid_attention, HookType.AROUND)
