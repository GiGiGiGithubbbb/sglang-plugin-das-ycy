from functools import lru_cache
import inspect
import logging

import torch

from hcu_sglang.utils.detection import is_hcu_native_fp8_supported


logger = logging.getLogger(__name__)
_logged = False


def indexer_enabled():
    from sglang.srt.environ import envs

    return (envs.SGLANG_ENABLE_M3_GFX938_PREFILL_INDEXER.get()
            and envs.SGLANG_ENABLE_M3_TRITON_FP8_ATTN_GEMM.get())


@lru_cache(maxsize=4)
def signature(function):
    return inspect.signature(function)


def around_indexer(original, *args, **kwargs):
    if not indexer_enabled():
        return original(*args, **kwargs)
    bound = signature(original).bind(*args, **kwargs)
    bound.apply_defaults()
    values = dict(bound.arguments)
    q = values["q"]
    if values["max_seqlen_k"] < 131072 or values["block_size_q"] != 1:
        return original(*args, **kwargs)
    if not q.is_cuda or not is_hcu_native_fp8_supported():
        return original(*args, **kwargs)
    if q.dtype != torch.bfloat16 or values["k_cache"].dtype != torch.bfloat16:
        return original(*args, **kwargs)
    from sglang.srt.runtime_context import get_spec

    if get_spec().speculative_algorithm is not None:
        raise NotImplementedError("M3 gfx938 prefill indexer is limited to non-speculative IFB")
    from .minimax_prefill_indexer import flash_prefill_with_topk_index

    values.pop("page_size", None)
    global _logged
    if not _logged:
        logger.info("[MiniMaxSparse HCU] gfx938 long prefill indexer q=%s max_k=%d dtype=%s",
                    tuple(q.shape), values["max_seqlen_k"], q.dtype)
        _logged = True
    return flash_prefill_with_topk_index(**values)


def register_hooks():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register("sglang.kernels.ops.attention.minimax_sparse.prefill.flash_with_topk_idx.flash_prefill_with_topk_index",
                          around_indexer, HookType.AROUND)
