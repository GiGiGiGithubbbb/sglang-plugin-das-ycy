from __future__ import annotations

import inspect
import logging
from typing import Any, Callable

import torch
from torch import nn

from hcu_sglang.utils.detection import is_hcu


logger = logging.getLogger(__name__)


def _enabled() -> bool:
    from sglang.srt.environ import envs

    return (
        is_hcu()
        and envs.SGLANG_USE_LIGHTOP_CHANNEL_FP8.get()
        and envs.SGLANG_OPT_USE_MINIMAX_FUSED_CHANNEL_FP8_QKV_INDEX.get()
    )


def _lightop_norm_quant_enabled() -> bool:
    from sglang.srt.utils import get_bool_env_var

    return (
        is_hcu()
        and get_bool_env_var("SGLANG_USE_LIGHTOP_CHANNEL_FP8")
        and get_bool_env_var("SGLANG_USE_LIGHTOP_GEMMA_RMSNORM")
        and get_bool_env_var(
            "SGLANG_OPT_USE_MINIMAX_LIGHTOP_GEMMA_RMSNORM_FP8_QUANT",
            default="false",
        )
    )


def after_decoder_init(result: Any, layer: Any, *args, **kwargs) -> Any:
    qkv = layer.self_attn.qkv_proj
    scheme = getattr(qkv, "scheme", None)
    strategy = getattr(scheme, "strategy", None)
    layer.use_lightop_gemma_rmsnorm_fp8_quant = bool(
        _lightop_norm_quant_enabled()
        and getattr(strategy, "value", strategy) == "channel"
        and not getattr(scheme, "is_static_input_scheme", True)
        and hasattr(qkv, "weight_scale")
        and getattr(qkv, "input_scale", None) is None
    )
    return result


def around_decoder_forward(
    original: Callable[..., Any],
    layer: Any,
    positions: torch.Tensor,
    hidden_states: torch.Tensor,
    forward_batch: Any,
    captured_last_layer_outputs: Any = None,
    **kwargs,
) -> Any:
    if is_hcu() and getattr(
        layer, "use_lightop_gemma_rmsnorm_fp8_quant", False
    ):
        kwargs.setdefault("quant_format", "lightop_fp8_per_token")
    return original(
        layer,
        positions,
        hidden_states,
        forward_batch,
        captured_last_layer_outputs=captured_last_layer_outputs,
        **kwargs,
    )


def _update_and_read_residual_lightop_fp8_per_token(
    norm: Any,
    hidden_states: torch.Tensor,
    residual: torch.Tensor | None,
    post_residual_addition: torch.Tensor | None,
) -> Any:
    if residual is None:
        output = norm.forward_with_lightop_fp8_quant(hidden_states)
        return output, hidden_states
    return norm.forward_with_lightop_fp8_quant(
        hidden_states,
        residual,
        post_residual_addition,
    )


def around_norm_quant_kernel(
    original: Callable[..., Any], quant_format: str
) -> Any:
    if _lightop_norm_quant_enabled() and quant_format == "lightop_fp8_per_token":
        return _update_and_read_residual_lightop_fp8_per_token
    return original(quant_format)


def after_attention_init(result: Any, attention: Any, *args, **kwargs) -> Any:
    from sglang.srt.environ import envs

    if not is_hcu() or not envs.SGLANG_ENABLE_M3_STACK1_QKNORM_ROUTE.get():
        return result

    from sglang.kernels.ops.attention.minimax_m3_qk_norm_rope import (
        sparse_qk_index_gemma_rmsnorm_rope_cache,
    )
    from sglang.srt.models import minimax_m3

    minimax_m3.sparse_qk_index_gemma_rmsnorm_rope_cache = (
        sparse_qk_index_gemma_rmsnorm_rope_cache
    )

    attention._use_fused_qknorm_rope = False
    attention._combined_qknorm_ok = False
    attention._can_use_rocm_qk_norm_rope_static = bool(
        attention.qk_norm_type == "per_head"
        and attention.use_gemma_norm
        and attention.q_norm.variance_epsilon == attention.k_norm.variance_epsilon
        and hasattr(attention.rotary_emb, "cos_sin_cache")
        and attention.rotary_emb.rotary_dim == attention.rotary_dim
        and attention.rotary_dim <= attention.head_dim
    )
    attention._can_use_rocm_index_qk_norm_rope_static = bool(
        attention.is_sparse_attention_layer
        and attention.use_gemma_norm
        and attention.index_q_norm.variance_epsilon
        == attention.index_k_norm.variance_epsilon
        and hasattr(attention.index_rotary_emb, "cos_sin_cache")
        and attention.index_rotary_emb.rotary_dim == attention.rotary_dim
        and attention.rotary_dim <= attention.idx_head_dim
    )
    attention._can_use_rocm_sparse_qk_index_norm_rope_static = bool(
        attention.is_sparse_attention_layer
        and attention._can_use_rocm_qk_norm_rope_static
        and attention._can_use_rocm_index_qk_norm_rope_static
        and attention.idx_head_dim == attention.head_dim
        and attention.index_q_norm.variance_epsilon
        == attention.q_norm.variance_epsilon
        and attention.index_k_norm.variance_epsilon
        == attention.q_norm.variance_epsilon
        and attention.index_rotary_emb is attention.rotary_emb
    )
    return result


def around_qk_norm_rope(
    original: Callable[..., Any],
    attention: Any,
    positions: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
) -> Any:
    if not is_hcu() or not attention._can_use_rocm_qk_norm_rope(positions, q, k):
        return original(attention, positions, q, k)

    from sglang.kernels.ops.attention.minimax_m3_qk_norm_rope import (
        qk_gemma_rmsnorm_rope,
    )

    return qk_gemma_rmsnorm_rope(
        q,
        k,
        attention.q_norm.weight.data,
        attention.k_norm.weight.data,
        positions,
        attention.rotary_emb.cos_sin_cache,
        attention.q_norm.variance_epsilon,
        attention.head_dim,
        attention.rotary_dim,
        attention.rotary_emb.is_neox_style,
    )


def around_sparse_qk_index_norm_rope(
    original: Callable[..., Any],
    attention: Any,
    positions: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    idx_q: torch.Tensor,
    idx_k: torch.Tensor,
) -> Any:
    if not is_hcu() or not attention._can_use_rocm_sparse_qk_index_norm_rope(
        positions, q, k, idx_q, idx_k
    ):
        return original(attention, positions, q, k, idx_q, idx_k)

    from sglang.kernels.ops.attention.minimax_m3_qk_norm_rope import (
        sparse_qk_index_gemma_rmsnorm_rope,
    )

    return sparse_qk_index_gemma_rmsnorm_rope(
        q,
        k,
        idx_q,
        idx_k,
        attention.q_norm.weight.data,
        attention.k_norm.weight.data,
        attention.index_q_norm.weight.data,
        attention.index_k_norm.weight.data,
        positions,
        attention.rotary_emb.cos_sin_cache,
        attention.q_norm.variance_epsilon,
        attention.head_dim,
        attention.rotary_dim,
        attention.rotary_emb.is_neox_style,
    )


def around_sparse_qk_index_norm_rope_cache(
    original: Callable[..., Any],
    attention: Any,
    positions: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    idx_q: torch.Tensor,
    idx_k: torch.Tensor,
    idx_v: torch.Tensor | None,
    forward_batch: Any,
) -> Any:
    if is_hcu():
        from sglang.srt.runtime_context import get_parallel

        if (
            get_parallel().dcp_enabled
            or getattr(forward_batch, "attn_cp_metadata", None) is not None
        ):
            return attention._sparse_qk_index_norm_rope(
                positions, q, k, idx_q, idx_k
            )
    return original(
        attention,
        positions,
        q,
        k,
        v,
        idx_q,
        idx_k,
        idx_v,
        forward_batch,
    )


def around_maybe_build_fused_qkv_index(
    original: Callable[..., Any], attention: Any
) -> Any:
    result = original(attention)
    if (
        not _enabled()
        or not attention._fuse_qkv_index_enabled
        or attention._fused_qkv_index is not None
    ):
        return result

    qp, ip = attention.qkv_proj, attention.index_qkv_proj
    qm = qp.quant_method
    qp_scheme = getattr(qp, "scheme", None)
    ip_scheme = getattr(ip, "scheme", None)
    strategy = getattr(qp_scheme, "strategy", None)
    strategy_name = getattr(strategy, "value", strategy)
    if not (
        qm is not None
        and type(ip.quant_method) is type(qm)
        and qp_scheme is not None
        and type(ip_scheme) is type(qp_scheme)
        and strategy_name == "channel"
        and getattr(qp_scheme, "is_static_input_scheme", True) is False
        and getattr(ip_scheme, "is_static_input_scheme", True) is False
        and hasattr(qp, "weight_scale")
        and hasattr(ip, "weight_scale")
        and getattr(qp, "input_scale", None) is None
        and getattr(ip, "input_scale", None) is None
    ):
        return result

    from sglang.srt.models import minimax_m3

    weight = torch.cat([qp.weight.data, ip.weight.data], dim=0).contiguous()
    weight_scale = torch.cat(
        [qp.weight_scale.data, ip.weight_scale.data], dim=0
    ).contiguous()
    holder_type = minimax_m3._FusedQKVIndexProj
    holder_args = (
        qm,
        weight,
        None,
        getattr(qp, "input_size_per_partition", qp.input_size),
        [qp.output_size_per_partition, ip.output_size_per_partition],
        getattr(qp, "orig_dtype", qp.params_dtype),
    )
    if "weight_scale" in inspect.signature(holder_type).parameters:
        holder = holder_type(
            qm,
            weight,
            None,
            weight_scale,
            qp_scheme,
            *holder_args[3:],
        )
    else:
        holder = holder_type(*holder_args)
    holder.scheme = qp_scheme
    if not hasattr(holder, "weight_scale"):
        holder.register_parameter(
            "weight_scale", nn.Parameter(weight_scale, requires_grad=False)
        )
    attention.add_module("fused_qkv_index_proj", holder)
    attention._fused_qkv_index = holder
    attention._hcu_channel_fp8_fused_qkv_index = True

    for module in (qp, ip):
        module.quant_method = None
        for name in ("weight", "weight_scale_inv", "weight_scale"):
            parameter = getattr(module, name, None)
            if isinstance(parameter, nn.Parameter):
                parameter.data = torch.empty(
                    0, dtype=parameter.dtype, device=parameter.device
                )
    return True


def after_build_fused_qkv_index(result: Any, model: nn.Module) -> Any:
    count = sum(
        bool(getattr(module, "_hcu_channel_fp8_fused_qkv_index", False))
        for module in model.modules()
    )
    if count:
        logger.info(
            "MiniMax channel-FP8 fused qkv+index projection enabled on %s layers",
            count,
        )
    return result


def register_hooks() -> None:
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    target = "sglang.srt.models.minimax_m3"
    HookRegistry.register(
        f"{target}.MiniMaxM3Attention.__init__",
        after_attention_init,
        HookType.AFTER,
    )
    HookRegistry.register(
        f"{target}.MiniMaxM3DecoderLayer.__init__",
        after_decoder_init,
        HookType.AFTER,
    )
    HookRegistry.register(
        f"{target}.MiniMaxM3DecoderLayer.forward",
        around_decoder_forward,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.layers.layer_boundary.residual.add_norm._norm_quant_kernel",
        around_norm_quant_kernel,
        HookType.AROUND,
    )
    HookRegistry.register(
        f"{target}.MiniMaxM3Attention._qk_norm_rope",
        around_qk_norm_rope,
        HookType.AROUND,
    )
    HookRegistry.register(
        f"{target}.MiniMaxM3Attention._sparse_qk_index_norm_rope",
        around_sparse_qk_index_norm_rope,
        HookType.AROUND,
    )
    HookRegistry.register(
        f"{target}.MiniMaxM3Attention._sparse_qk_index_norm_rope_cache",
        around_sparse_qk_index_norm_rope_cache,
        HookType.AROUND,
    )
    HookRegistry.register(
        f"{target}.MiniMaxM3Attention.maybe_build_fused_qkv_index",
        around_maybe_build_fused_qkv_index,
        HookType.AROUND,
    )
    HookRegistry.register(
        f"{target}.build_minimax_fused_qkv_index",
        after_build_fused_qkv_index,
        HookType.AFTER,
    )
