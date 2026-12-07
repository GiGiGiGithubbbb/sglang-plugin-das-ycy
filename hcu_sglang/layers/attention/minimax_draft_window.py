import triton
import triton.language as tl

from sglang.kernels.ops.speculative.cache_locs import _load_token_ids


@triton.jit
def generate_draft_decode_kv_indices_windowed_topk1(
    row_ids,
    ids,
    paged_kernel_lens,
    kv_indices,
    kv_indptr,
    row_stride,
    kv_indices_stride: tl.constexpr,
    kv_indptr_stride: tl.constexpr,
    bs_upper: tl.constexpr,
    iter_upper: tl.constexpr,
    window_size: tl.constexpr,
    page_size: tl.constexpr,
    ENTRY_PAGE_SIZE: tl.constexpr = 1,
    v2p=None,
    TRANSLATE: tl.constexpr = False,
):
    BLOCK_SIZE: tl.constexpr = 128
    step_id = tl.program_id(axis=0)
    bid = tl.program_id(axis=1)
    num_seqs = tl.num_programs(axis=1)

    kv_indices += kv_indices_stride * step_id
    kv_indptr += kv_indptr_stride * step_id
    num_step_tokens = step_id + 1
    max_prefix_len = window_size - num_step_tokens

    seq_len = tl.load(paged_kernel_lens + bid)
    prefix_len = tl.minimum(seq_len, max_prefix_len)
    prefix_start = seq_len - prefix_len

    prior = tl.arange(0, bs_upper)
    prior_seq_lens = tl.load(paged_kernel_lens + prior, mask=prior < bid, other=0)
    prior_prefix_lens = tl.minimum(prior_seq_lens, max_prefix_len)
    packed_offset = tl.sum(prior_prefix_lens) + bid * num_step_tokens

    kv_ptr = kv_indices + packed_offset
    row_ptr = ids + tl.load(row_ids + bid) * row_stride
    copy_offset = tl.arange(0, BLOCK_SIZE)
    num_loop = tl.cdiv(prefix_len, BLOCK_SIZE)
    for _ in range(num_loop):
        mask = copy_offset < prefix_len
        data = _load_token_ids(
            row_ptr,
            prefix_start + copy_offset,
            mask,
            v2p,
            page_size,
            ENTRY_PAGE_SIZE,
            TRANSLATE,
        )
        tl.store(kv_ptr + copy_offset, data, mask=mask)
        copy_offset += BLOCK_SIZE

    extend_offset = tl.arange(0, iter_upper)
    extend_data = _load_token_ids(
        row_ptr,
        seq_len + extend_offset,
        extend_offset < num_step_tokens,
        v2p,
        page_size,
        ENTRY_PAGE_SIZE,
        TRANSLATE,
    )
    tl.store(
        kv_ptr + prefix_len + extend_offset,
        extend_data,
        mask=extend_offset < num_step_tokens,
    )

    zid = bid
    if zid == 0:
        zid = num_seqs
    indptr_seq_lens = tl.load(
        paged_kernel_lens + prior, mask=prior < zid, other=0
    )
    indptr_prefix_lens = tl.minimum(indptr_seq_lens, max_prefix_len)
    tl.store(
        kv_indptr + zid,
        tl.sum(indptr_prefix_lens) + zid * num_step_tokens,
    )
