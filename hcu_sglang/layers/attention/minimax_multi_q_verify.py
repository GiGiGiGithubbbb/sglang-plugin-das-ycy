from contextvars import ContextVar

import triton
import triton.language as tl


_verify_group_size = ContextVar("hcu_m3_verify_group_size", default=1)


def enabled():
    from sglang.srt.environ import envs

    return envs.SGLANG_OPT_USE_MINIMAX_MULTI_Q_VERIFY_SCORE.get()


@triton.heuristics(
    {
        "REQUEST_BATCH_SIZE_BUCKET": lambda args: triton.next_power_of_2(
            args["request_batch_size"]
        ),
        "BLOCK_SIZE_H": lambda args: max(
            16, triton.next_power_of_2(args["gqa_group_size"])
        ),
        "BLOCK_SIZE_D": lambda args: triton.next_power_of_2(args["head_dim"]),
    }
)
@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE_N": 128}, num_warps=2, num_stages=1),
        triton.Config({"BLOCK_SIZE_N": 128}, num_warps=4, num_stages=1),
    ],
    key=[
        "REQUEST_BATCH_SIZE_BUCKET",
        "gqa_group_size",
        "head_dim",
        "block_size",
        "SCORE_TYPE",
    ],
)
@triton.jit
def _multi_q_score(
    q_ptr,
    k_cache_ptr,
    req_to_token_ptr,
    score_ptr,
    seq_lens,
    slot_ids,
    max_slots,
    request_batch_size,
    gqa_group_size: tl.constexpr,
    head_dim,
    block_size: tl.constexpr,
    topk: tl.constexpr,
    sm_scale,
    k_scale,
    init_blocks,
    local_blocks,
    stride_q_b,
    stride_q_h,
    stride_q_d,
    stride_k_s,
    stride_k_h,
    stride_k_d,
    stride_r2t_b,
    stride_s_h,
    stride_s_b,
    stride_s_n,
    REQUEST_BATCH_SIZE_BUCKET: tl.constexpr,
    BLOCK_SIZE_H: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_D: tl.constexpr,
    NUM_KV_CHUNKS: tl.constexpr,
    VERIFY_GROUP_SIZE: tl.constexpr,
    SCORE_TYPE: tl.constexpr,
    SKIP_TRIVIAL_TOPK_SCORE: tl.constexpr,
    IS_FP8: tl.constexpr,
):
    tl.static_assert(VERIFY_GROUP_SIZE >= 2 and VERIFY_GROUP_SIZE <= 5)
    tl.static_assert(SCORE_TYPE == "max" or SCORE_TYPE == "lse")
    tl.static_assert(BLOCK_SIZE_N >= block_size)
    blocks_per_k_block: tl.constexpr = BLOCK_SIZE_N // block_size

    pid_request_chunk = tl.program_id(0)
    pid_kv_head = tl.program_id(1)
    pid_request = pid_request_chunk % request_batch_size
    pid_chunk = pid_request_chunk // request_batch_size

    offsets_h = tl.arange(0, BLOCK_SIZE_H)
    offsets_n = tl.arange(0, BLOCK_SIZE_N)
    offsets_d = tl.arange(0, BLOCK_SIZE_D)
    offsets_block = tl.arange(0, blocks_per_k_block)

    verify_index = offsets_h // gqa_group_size
    head_in_group = offsets_h % gqa_group_size
    valid_row = verify_index < VERIFY_GROUP_SIZE
    flat_batch = pid_request * VERIFY_GROUP_SIZE + verify_index
    query_head = pid_kv_head * gqa_group_size + head_in_group

    row_seq_lens = tl.load(
        seq_lens + flat_batch, mask=valid_row, other=0
    ).to(tl.int32)
    max_seq_len = tl.max(row_seq_lens, axis=0)
    max_num_blocks = (max_seq_len + block_size - 1) // block_size
    if SKIP_TRIVIAL_TOPK_SCORE:
        if max_num_blocks <= topk:
            return

    chunk_size_blocks = tl.cdiv(max_num_blocks, NUM_KV_CHUNKS)
    chunk_start_block = pid_chunk * chunk_size_blocks
    chunk_end_block = tl.minimum(
        chunk_start_block + chunk_size_blocks, max_num_blocks
    )
    if chunk_start_block >= chunk_end_block:
        return
    chunk_start = chunk_start_block * block_size
    chunk_end = tl.minimum(chunk_end_block * block_size, max_seq_len)

    first_flat_batch = pid_request * VERIFY_GROUP_SIZE
    slot = (
        tl.load(slot_ids + first_flat_batch).to(tl.int64) + max_slots
    ) % max_slots
    row_ptr = req_to_token_ptr + slot * stride_r2t_b

    query_offsets = (
        flat_batch[:, None] * stride_q_b
        + query_head[:, None] * stride_q_h
        + offsets_d[None, :] * stride_q_d
    )
    query = tl.load(
        q_ptr + query_offsets,
        mask=valid_row[:, None] & (offsets_d[None, :] < head_dim),
        other=0.0,
    )
    dim_mask = offsets_d < head_dim
    row_num_blocks = (row_seq_lens + block_size - 1) // block_size
    local_start = tl.maximum(0, row_num_blocks - local_blocks)

    prefetch_positions = chunk_start + offsets_n
    prefetch_mask = prefetch_positions < max_seq_len
    prefetched_slots = tl.load(
        row_ptr + prefetch_positions, mask=prefetch_mask, other=0
    ).to(tl.int64)

    for position in range(chunk_start, chunk_end, BLOCK_SIZE_N):
        positions = position + offsets_n
        slots = (prefetched_slots + max_slots) % max_slots
        next_position = position + BLOCK_SIZE_N
        if next_position < chunk_end:
            next_positions = next_position + offsets_n
            prefetch_mask = next_positions < max_seq_len
            prefetched_slots = tl.load(
                row_ptr + next_positions, mask=prefetch_mask, other=0
            ).to(tl.int64)

        key_offsets = (
            slots[None, :] * stride_k_s
            + pid_kv_head * stride_k_h
            + offsets_d[:, None] * stride_k_d
        )
        key = tl.load(
            k_cache_ptr + key_offsets,
            mask=dim_mask[:, None] & (positions[None, :] < max_seq_len),
            other=0.0,
        )
        if IS_FP8:
            key = key.to(query.dtype)

        causal_mask = valid_row[:, None] & (
            positions[None, :] < row_seq_lens[:, None]
        )
        query_key = tl.dot(query, key) * (
            sm_scale * 1.4426950409 * k_scale
        )
        query_key = tl.where(causal_mask, query_key, float("-inf"))
        block_score = tl.reshape(
            query_key,
            (BLOCK_SIZE_H, blocks_per_k_block, block_size),
            can_reorder=False,
        )
        sub_max = tl.max(block_score, axis=2)
        if SCORE_TYPE == "max":
            block_score = sub_max
        else:
            block_score = sub_max + tl.log2(
                tl.sum(tl.exp2(block_score - sub_max[:, :, None]), axis=2)
            )
            block_score = tl.where(
                block_score != block_score, float("-inf"), block_score
            )

        current_block = position // block_size + offsets_block
        is_init = current_block[None, :] < init_blocks
        is_local = (current_block[None, :] >= local_start[:, None]) & (
            current_block[None, :] < row_num_blocks[:, None]
        )
        block_score = tl.where(
            is_local, 1e29, tl.where(is_init, 1e30, block_score)
        )
        score_offsets = (
            query_head[:, None] * stride_s_h
            + flat_batch[:, None] * stride_s_b
            + current_block[None, :] * stride_s_n
        )
        store_mask = valid_row[:, None] & (
            current_block[None, :] < row_num_blocks[:, None]
        )
        tl.store(
            score_ptr + score_offsets,
            block_score.to(score_ptr.dtype.element_ty),
            mask=store_mask,
        )


class ScoreKernel:
    original = None

    @classmethod
    def __class_getitem__(cls, grid):
        original_launcher = cls.original[grid]

        def launch(*args, **kwargs):
            group_size = _verify_group_size.get()
            if group_size <= 1:
                return original_launcher(*args, **kwargs)
            flat_batch_size = int(args[7])
            if flat_batch_size % group_size:
                raise RuntimeError(
                    "MiniMax verify rows are not divisible by the query group"
                )
            request_batch_size = flat_batch_size // group_size
            num_kv_heads = int(args[1].shape[1])
            target = max(
                1,
                min(
                    256,
                    4096 // max(1, request_batch_size * num_kv_heads),
                ),
            )
            num_chunks = 1 << (target.bit_length() - 1)
            launch_args = list(args)
            launch_args[7] = request_batch_size
            return _multi_q_score[
                (request_batch_size * num_chunks, num_kv_heads)
            ](
                *launch_args,
                NUM_KV_CHUNKS=num_chunks,
                VERIFY_GROUP_SIZE=group_size,
                SCORE_TYPE=kwargs["SCORE_TYPE"],
                SKIP_TRIVIAL_TOPK_SCORE=kwargs[
                    "SKIP_TRIVIAL_TOPK_SCORE"
                ],
                IS_FP8=kwargs["IS_FP8"],
            )

        return launch


def around_forward_decode(
    original,
    backend,
    q,
    k,
    v,
    layer,
    forward_batch,
    *args,
    **kwargs,
):
    mode = getattr(forward_batch, "forward_mode", None)
    draft_tokens = int(
        getattr(backend, "speculative_num_draft_tokens", 0) or 0
    )
    group_size = (
        draft_tokens
        if enabled()
        and mode is not None
        and getattr(mode, "is_target_verify", lambda: False)()
        and draft_tokens in (2, 3, 4, 5)
        else 1
    )
    token = _verify_group_size.set(group_size)
    try:
        return original(
            backend,
            q,
            k,
            v,
            layer,
            forward_batch,
            *args,
            **kwargs,
        )
    finally:
        _verify_group_size.reset(token)


def register_hooks():
    from sglang.kernels.ops.attention.minimax_sparse.decode import (
        flash_with_topk_idx,
    )
    from sglang.srt.layers.attention import minimax_sparse_backend
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    del minimax_sparse_backend
    ScoreKernel.original = flash_with_topk_idx._decode_score_kernel
    HookRegistry.register(
        "sglang.kernels.ops.attention.minimax_sparse.decode.flash_with_topk_idx._decode_score_kernel",
        ScoreKernel,
        HookType.REPLACE,
    )
    HookRegistry.register(
        "sglang.srt.layers.attention.minimax_sparse_backend.MiniMaxSparseAttnBackend.forward_decode",
        around_forward_decode,
        HookType.AROUND,
    )
