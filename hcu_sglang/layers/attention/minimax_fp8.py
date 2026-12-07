import inspect
from functools import lru_cache
import logging

import torch

from hcu_sglang.utils.detection import get_gcn_arch, is_hcu_native_fp8_supported


logger = logging.getLogger(__name__)
_logged = set()


@lru_cache(maxsize=8)
def signature(function):
    return inspect.signature(function)


def enabled():
    from sglang.srt.environ import envs

    return envs.SGLANG_ENABLE_M3_TRITON_FP8_ATTN_GEMM.get()


def flash_mla_prefill_enabled():
    from sglang.srt.environ import envs

    option = getattr(envs, "SGLANG_OPT_USE_MINIMAX_FLASH_MLA_GFX938", None)
    return option is not None and option.get()


def after_backend_init(result, backend, runner, *args, **kwargs):
    if not enabled():
        return result
    from sglang.srt.arg_groups.overrides import resolving_view

    config = resolving_view(runner.server_args)
    if not get_gcn_arch().startswith("gfx938"):
        raise RuntimeError("M3 Triton FP8 attention requires gfx938")
    if config.attention_backend != "triton" or config.kv_cache_dtype != "fp8_e4m3":
        raise RuntimeError("M3 Triton FP8 attention requires Triton and fp8_e4m3 KV")
    if config.attn_cp_size != 1:
        raise NotImplementedError("M3 HCU FP8 attention is validated only with attention CP=1")
    if backend.kv_pool.main_pool.dtype != torch.float8_e4m3fn:
        raise RuntimeError("M3 main KV pool must use e4m3fn")
    if backend.kv_pool.index_k_pool is None or backend.kv_pool.index_k_pool.dtype != runner.dtype:
        raise RuntimeError("M3 FP8 main attention preserves index-K in model dtype")
    if backend.fp8_attn_gemm:
        raise RuntimeError("M3 HCU main-only FP8 cannot enable the SM100 indexer mode")
    if backend.use_dense_sparse_decode or backend.hisparse_coordinator is not None:
        raise NotImplementedError("M3 HCU FP8 attention does not support dense-sparse/HiSparse")
    backend.is_hip = True
    backend.triton_fp8_main_attn_gemm = True
    logger.info("[MiniMaxSparse HCU] triton_fp8_main_attn_gemm=True main=%s index=%s",
                backend.kv_pool.main_pool.dtype, backend.kv_pool.index_k_pool.dtype)
    return result


def quantize_q(q, scale):
    if q.dtype == torch.float8_e4m3fn:
        return q
    return (q if scale is None else q / scale).to(torch.float8_e4m3fn)


def dispatch(original, mode, args, kwargs):
    if mode == "prefill" and flash_mla_prefill_enabled():
        bound = signature(original).bind(*args, **kwargs)
        bound.apply_defaults()
        values = dict(bound.arguments)
        q = values["q"]
        if not q.is_cuda:
            return original(*args, **kwargs)
        if not get_gcn_arch().startswith("gfx938"):
            raise RuntimeError("M3 FlashMLA prefill requires gfx938")
        from .minimax_flash_mla_prefill import (
            flash_prefill_with_gqa_share_sparse as implementation,
        )

        if "prefill_flash_mla" not in _logged:
            logger.info(
                "[MiniMaxSparse HCU] prefill FlashMLA q=%s kv=%s shape=%s",
                q.dtype,
                values["k_cache"].dtype,
                tuple(q.shape),
            )
            _logged.add("prefill_flash_mla")
        return implementation(**values)
    if not enabled():
        return original(*args, **kwargs)
    bound = signature(original).bind(*args, **kwargs)
    bound.apply_defaults()
    values = dict(bound.arguments)
    q = values["q"]
    if not q.is_cuda or not is_hcu_native_fp8_supported():
        return original(*args, **kwargs)
    if values["k_cache"].dtype != torch.float8_e4m3fn or values["v_cache"].dtype != torch.float8_e4m3fn:
        raise ValueError("M3 FP8 main attention requires e4m3fn K and V")
    if mode == "prefill":
        if values.pop("loc_mapping", None) is not None:
            raise NotImplementedError("M3 HCU FP8 prefill does not support HiSparse")
        from .minimax_fp8_prefill import flash_prefill_with_gqa_share_sparse as implementation
    else:
        if values.pop("hisparse_slots", None) is not None:
            raise NotImplementedError("M3 HCU FP8 decode does not support HiSparse")
        values.pop("page_size", None)
        from .minimax_fp8_decode import flash_decode_with_gqa_share_sparse as implementation
    values["q"] = quantize_q(q, values.get("q_scale"))
    if mode not in _logged:
        logger.info("[MiniMaxSparse HCU] %s FP8 QK/PV q=%s kv=%s scale=%s shape=%s",
                    mode, values["q"].dtype, values["k_cache"].dtype,
                    values.get("q_scale"), tuple(q.shape))
        _logged.add(mode)
    return implementation(**values)


def around_prefill(original, *args, **kwargs):
    return dispatch(original, "prefill", args, kwargs)


def around_decode(original, *args, **kwargs):
    return dispatch(original, "decode", args, kwargs)


def register_hooks():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register("sglang.srt.layers.attention.minimax_sparse_backend.MiniMaxSparseAttnBackend.__init__",
                          after_backend_init, HookType.AFTER)
    HookRegistry.register("sglang.kernels.ops.attention.minimax_sparse.prefill.topk_sparse.flash_prefill_with_gqa_share_sparse",
                          around_prefill, HookType.AROUND)
    HookRegistry.register("sglang.kernels.ops.attention.minimax_sparse.decode.topk_sparse.flash_decode_with_gqa_share_sparse",
                          around_decode, HookType.AROUND)
