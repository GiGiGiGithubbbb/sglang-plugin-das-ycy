from __future__ import annotations

import functools
from typing import Optional

import torch

from sglang.srt.environ import envs
from sglang.kernels.ops.attention.minimax_sparse.common.utils import unit_scale


_SCALE_TENSORS = {}


@functools.lru_cache(maxsize=1)
def _load_flash_mla():
    from flash_mla import flash_mla_sparse_fwd, msa128_expand_block_indexes

    if not callable(flash_mla_sparse_fwd) or not callable(
        msa128_expand_block_indexes
    ):
        raise RuntimeError("flash_mla MSA128 prefill callables are unavailable")
    return flash_mla_sparse_fwd, msa128_expand_block_indexes


def _page_table(req_to_token, slot_ids, seq_lens, page_size):
    max_pages = (req_to_token.shape[1] + page_size - 1) // page_size
    pages = torch.arange(max_pages, device=req_to_token.device, dtype=torch.long)
    first = (pages * page_size).clamp_max(req_to_token.shape[1] - 1)
    physical = torch.div(
        req_to_token[slot_ids.to(torch.long).reshape(-1, 1), first.reshape(1, -1)],
        page_size,
        rounding_mode="floor",
    ).to(torch.int32)
    live = torch.div(
        seq_lens.to(torch.long) + page_size - 1,
        page_size,
        rounding_mode="floor",
    ).reshape(-1, 1)
    return torch.where(
        pages.reshape(1, -1) < live,
        physical,
        physical.new_full((), -1),
    )


def _scale_tensor(value, like):
    value = float(value)
    key = (like.device.type, like.device.index, value)
    scale = _SCALE_TENSORS.get(key)
    if scale is None:
        scale = torch.tensor([value], dtype=torch.float32, device=like.device)
        _SCALE_TENSORS[key] = scale
    return scale


def _quantize_q(q, scale):
    if q.dtype == torch.float8_e4m3fn:
        return q
    return (q if scale == 1.0 else q / scale).to(torch.float8_e4m3fn)


def flash_prefill_with_gqa_share_sparse(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    sink: Optional[torch.Tensor],
    req_to_token: torch.Tensor,
    slot_ids: torch.Tensor,
    topk_idx: torch.Tensor,
    block_size_q: int,
    block_size_k: int,
    cu_seqlens: torch.Tensor,
    seq_lens: torch.Tensor,
    prefix_lens: torch.Tensor,
    max_seqlen_q: int,
    sm_scale: Optional[float] = None,
    use_tma: bool = True,
    cu_seqblocks_q: Optional[torch.Tensor] = None,
    max_seqblock_q: Optional[int] = None,
    q_scale: Optional[float] = None,
    k_scale: Optional[float] = None,
    v_scale: Optional[float] = None,
    loc_mapping: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if sink is not None or loc_mapping is not None:
        raise NotImplementedError("M3 FlashMLA prefill does not support sink/HiSparse")
    fp8 = k_cache.dtype == torch.float8_e4m3fn
    if fp8:
        if v_cache.dtype != torch.float8_e4m3fn:
            raise ValueError("M3 FlashMLA FP8 prefill requires e4m3fn K/V cache")
        if q.dtype not in (torch.bfloat16, torch.float8_e4m3fn):
            raise ValueError(f"M3 FlashMLA FP8 prefill requires BF16/FP8 Q, got {q.dtype}")
        if k_scale is None or v_scale is None:
            raise ValueError("M3 FlashMLA FP8 prefill requires calibrated K/V scales")
    elif q.dtype != torch.bfloat16:
        raise ValueError(f"M3 FlashMLA BF16 prefill requires BF16 Q, got {q.dtype}")
    elif k_cache.dtype != torch.bfloat16 or v_cache.dtype != torch.bfloat16:
        raise ValueError("M3 FlashMLA BF16 prefill requires BF16 K/V cache")
    if q.shape[1:] != (64, 128):
        raise ValueError(f"M3 FlashMLA prefill requires Q64/D128, got {q.shape}")
    if k_cache.shape[1:] != (4, 128) or v_cache.shape[1:] != (4, 128):
        raise ValueError("M3 FlashMLA prefill requires KV4/D128")
    if block_size_k != 128 or topk_idx.shape != (4, q.shape[0], 16):
        raise ValueError("M3 FlashMLA prefill requires block128 and exact Top16")
    page_table = _page_table(req_to_token, slot_ids, seq_lens, block_size_k)
    flash_mla_sparse_fwd, expand = _load_flash_mla()
    indices = expand(
        topk_idx.permute(1, 0, 2).contiguous().to(torch.int32),
        causal=True,
        qo_offset=prefix_lens.to(torch.int32),
        seqused_k=seq_lens.to(torch.int32),
        page_table=page_table,
        cu_seqlens_q=cu_seqlens.to(torch.int32),
        s_q_axis=0,
    )
    scale = 128**-0.5 if sm_scale is None else sm_scale
    if fp8:
        q_scale = unit_scale(q_scale)
        p_scale = float(envs.SGLANG_M3_TRITON_FP8_P_SCALE.get())
        if not 0.0 < p_scale <= 448.0:
            raise ValueError(
                "SGLANG_M3_TRITON_FP8_P_SCALE must be in (0, 448] for e4m3fn, "
                f"got {p_scale}"
            )
        output, _, _ = flash_mla_sparse_fwd(
            _quantize_q(q, q_scale),
            k_cache,
            indices,
            sm_scale=scale,
            d_v=128,
            v=v_cache,
            q_scale=_scale_tensor(q_scale, q),
            k_scale=_scale_tensor(k_scale, q),
            v_scale=_scale_tensor(v_scale, q),
            p_scale=_scale_tensor(p_scale, q),
        )
        return output
    output, _, _ = flash_mla_sparse_fwd(
        q,
        k_cache,
        indices,
        sm_scale=scale * unit_scale(q_scale) * unit_scale(k_scale),
        d_v=128,
        v=v_cache,
    )
    v_scale = unit_scale(v_scale)
    return output if v_scale == 1.0 else output * v_scale
