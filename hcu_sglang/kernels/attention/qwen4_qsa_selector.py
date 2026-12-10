import torch
import triton
import triton.language as tl

from .qwen4_qsa_parallel import _main_page_kernel_args, _store_main_page_table


@triton.jit
def _fa_mmac_dims():
    # Each native pair of MMACs reads the low four BF16 values from all
    # four Vec8 fragments, then the high four from those same fragments.
    d = tl.arange(0, 128)
    return d // 32 * 32 + d % 16 // 4 * 8 + d % 4 + d % 32 // 16 * 4


@triton.jit
def _score_key_tile(q, keys, page_table, req, start, count, pages, table_stride,
                    cache_page_stride, cache_token_stride, TILE: tl.constexpr,
                    NATURAL_LOAD: tl.constexpr = False, PACKED_MMAC: tl.constexpr = False):
    groups = start + tl.arange(0, TILE)
    if NATURAL_LOAD or PACKED_MMAC:
        dim = tl.arange(0, 128)
    else:
        dim = _fa_mmac_dims()
    page = tl.load(page_table + req * table_stride + groups // 16, groups < count, other=-1)
    valid = (groups < count) & (page >= 0) & (page < pages)
    k = tl.load(keys + page.to(tl.int64)[:, None] * cache_page_stride
                + (groups % 16)[:, None] * cache_token_stride + dim[None, :],
                valid[:, None], other=0.0)
    if NATURAL_LOAD:
        fragments = tl.reshape(k, (TILE, 4, 4, 2, 4))
        k = tl.reshape(tl.permute(fragments, (0, 1, 3, 2, 4)), (TILE, 128))
    dots = tl.dot(k, q, out_dtype=tl.float32)
    head = tl.arange(0, 16)
    partial = tl.maximum(dots, 0.0)
    h0 = tl.sum(tl.where(head[None, :] == 0, partial, 0.0), 1)
    h1 = tl.sum(tl.where(head[None, :] == 1, partial, 0.0), 1)
    h2 = tl.sum(tl.where(head[None, :] == 2, partial, 0.0), 1)
    h3 = tl.sum(tl.where(head[None, :] == 3, partial, 0.0), 1)
    score = ((h0 + h1) + (h2 + h3)) * 0.0883883461356163
    score_bits = tl.where(valid, score, 0.0).to(tl.uint32, bitcast=True).to(tl.uint64)
    rank_bits = tl.where(valid, score_bits + 1, 0)
    packed = (rank_bits << 32) | (groups + 1).to(tl.uint64)
    return tl.where(groups < count, packed, 0)


@triton.jit
def _qsa_select_score_expand(query, keys, page_table, requests, positions,
                             lengths, row_lengths, output, num_requests, table_width, pages,
                             q_row_stride, q_head_stride, cache_page_stride, cache_token_stride,
                             table_stride, row_len_stride, TILE: tl.constexpr, CHUNK: tl.constexpr,
                             DETERMINISTIC: tl.constexpr, MASK_ROW: tl.constexpr,
                             NATURAL_LOAD: tl.constexpr = False, PACKED_MMAC: tl.constexpr = False,
                             main_req_to_token=None, main_row_requests=None, main_pages=None,
                             MAIN_LAYOUT: tl.constexpr = None):
    row = tl.program_id(0)
    req = tl.load(requests + row)
    valid_req = (req >= 0) & (req < num_requests)
    length = tl.maximum(0, tl.load(lengths + req, valid_req, other=0))
    pos = tl.load(positions + row)
    causal = tl.maximum(0, tl.minimum(pos, length.to(tl.int64) - 1) + 1).to(tl.int32)
    count = tl.minimum(causal // 4, table_width * 16)
    rank = tl.arange(0, 512)
    if count > 512:
        head = tl.arange(0, 16)
        if PACKED_MMAC:
            dim = tl.arange(0, 128)
        else:
            dim = _fa_mmac_dims()
        q = tl.load(query + row * q_row_stride + head[None, :] * q_head_stride
                    + dim[:, None], head[None, :] < 4, other=0.0)
        winners = tl.full((512,), 0, tl.uint64)
        offset = tl.arange(0, CHUNK)
        for chunk in range(0, tl.cdiv(count, CHUNK)):
            scores = tl.full((CHUNK,), 0, tl.uint64)
            chunk_start = chunk * CHUNK
            for tile in range(0, tl.cdiv(tl.minimum(CHUNK, count - chunk_start), TILE)):
                packed = _score_key_tile(
                    q, keys, page_table, req, chunk_start + tile * TILE, count, pages,
                    table_stride, cache_page_stride, cache_token_stride, TILE,
                    NATURAL_LOAD, PACKED_MMAC,
                )
                scores = tl.where(offset // TILE == tile, tl.gather(packed, offset % TILE, 0), scores)
            best = tl.gather(tl.sort(scores, descending=True), rank, 0)
            if chunk == 0:
                winners = best
            else:
                joined = tl.reshape(tl.join(winners, best), (1024,))
                winners = tl.gather(tl.sort(joined, descending=True), rank, 0)
        group = (winners & 0xffffffff).to(tl.int32) - 1
        group = tl.sort(group, descending=DETERMINISTIC)
    else:
        if DETERMINISTIC:
            group = tl.where(rank < count, count - 1 - rank, -1)
        else:
            group = tl.where(rank < count, rank, -1)

    out = output + row * 2051
    lane = tl.arange(0, 4)
    if MASK_ROW:
        limit = tl.load(row_lengths + row * row_len_stride)
    if DETERMINISTIC:
        tail = causal % 4
        token = tl.where(group[:, None] >= 0, group[:, None] * 4 + 3 - lane[None, :], -1)
        tail_token = causal - 1 - lane
        if MASK_ROW:
            token = tl.where(token >= limit, -1, token)
            tail_token = tl.where(tail_token >= limit, -1, tail_token)
        tl.store(out + tail + rank[:, None] * 4 + lane[None, :], token)
        tl.store(out + lane, tail_token, lane < tail)
        tl.store(out + 2048 + lane, -1, (lane >= tail) & (lane < 3))
    else:
        prefix = tl.minimum(count, 512) * 4
        tail_start = pos - pos % 4
        tail = tl.where((pos >= 0) & (pos % 4 != 3), pos % 4 + 1, 0)
        col = rank[:, None] * 4 + lane[None, :]
        i = col - prefix
        tail_value = tl.where((i >= 0) & (i < tail) & (tail_start + i < length), tail_start + i, -1)
        token = tl.where(col < prefix, group[:, None] * 4 + lane[None, :], tail_value)
        extra = 2048 + lane - prefix
        extra_value = tl.where((extra >= 0) & (extra < tail) & (tail_start + extra < length),
                               tail_start + extra, -1)
        if MASK_ROW:
            token = tl.where(token >= limit, -1, token)
            extra_value = tl.where(extra_value >= limit, -1, extra_value)
        tl.store(out + col, token)
        tl.store(out + 2048 + lane, extra_value, lane < 3)
    if MAIN_LAYOUT is not None:
        _store_main_page_table(main_req_to_token, main_row_requests, main_pages, row, MAIN_LAYOUT)


def select_qwen4_qsa_tokens(
    query, key_cache, page_table, token_to_req, query_positions, sequence_lengths,
    *, max_visible_groups=2048, deterministic=False, row_sequence_lengths=None, backend="triton",
    main_page_metadata=None,
):
    """Select Qwen4 sparse attention tokens with a shape-selected Triton schedule.

    The default mode emits ascending group IDs with ascending tokens inside each
    group. FA's default atomic group order is unspecified. Deterministic mode
    ranks equal scores by larger group ID, then emits descending token positions.
    max_visible_groups is a sizing hint. Longer live rows are processed in chunks.
    Use backend="fa" to run the installed FlashAttention selector and its row mask.
    On gfx936, deterministic masked selection with a [M,1152] per-row page
    table and 0 < M < 128 scores four adjacent queries together when their key pages match, then selects
    and masks tokens in a second Triton launch. Other nonempty shapes use a
    single Triton launch. "auto_4k" is a compatibility alias for "triton".
    """
    rows = query.shape[0]
    tensors = (key_cache, page_table, token_to_req, query_positions, sequence_lengths)
    if not query.is_cuda or any(t.device != query.device for t in tensors):
        raise ValueError("all inputs must share a GPU")
    if (query.ndim != 3 or query.shape[1:] != (4, 128) or key_cache.ndim != 4
            or key_cache.shape[1:] != (16, 1, 128)):
        raise ValueError("expected Q [M,4,128] and page16 K [pages,16,1,128]")
    if query.dtype != torch.bfloat16 or key_cache.dtype != torch.bfloat16:
        raise TypeError("Qwen4 QSA requires BF16 query and cache")
    if query.stride(-1) != 1 or key_cache.stride(-1) != 1:
        raise ValueError("head channels must be contiguous")
    if (page_table.ndim != 2 or page_table.dtype != torch.int32 or page_table.stride(-1) != 1
            or sequence_lengths.shape != (page_table.shape[0],)
            or sequence_lengths.dtype != torch.int32 or not sequence_lengths.is_contiguous()):
        raise ValueError("expected an int32 page table and one contiguous int32 length per request")
    for vector, dtypes in ((token_to_req, (torch.int32,)), (query_positions, (torch.int32, torch.int64))):
        if vector.shape != (rows,) or vector.dtype not in dtypes or not vector.is_contiguous():
            raise ValueError("expected contiguous int32 row requests and integer query positions")
    if not isinstance(max_visible_groups, int) or max_visible_groups < 1:
        raise ValueError("max_visible_groups must be a positive integer")
    if row_sequence_lengths is not None and (
        row_sequence_lengths.device != query.device or row_sequence_lengths.shape != (rows,)
        or row_sequence_lengths.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError("expected one int32 or int64 bound per query row on the query device")
    if backend not in ("triton", "fa", "auto_4k"):
        raise ValueError("backend must be 'triton', 'fa' or 'auto_4k'")
    if backend == "fa" and main_page_metadata is not None:
        raise ValueError("main KV page-table output requires the Triton selector")
    if rows == 0:
        return torch.empty((0, 2051), dtype=torch.int32, device=query.device)
    if backend == "fa":
        from flash_attn.flash_attn_interface import qsa_paged_select_tokens_func

        indices = qsa_paged_select_tokens_func(
            query, key_cache, page_table, token_to_req, query_positions.to(torch.int64), sequence_lengths,
            2048, 4, deterministic=deterministic,
        )
        if row_sequence_lengths is not None:
            indices = indices.masked_fill(indices >= row_sequence_lengths[:, None], -1)
        return indices
    properties = torch.cuda.get_device_properties(query.device)
    gfx936 = getattr(properties, "gcnArchName", "").split(":")[0] == "gfx936"
    if (gfx936 and rows < 128 and deterministic and row_sequence_lengths is not None
            and page_table.shape == (rows, 1152)):
        from .qwen4_qsa_grouped import select_qwen4_qsa_parallel

        return select_qwen4_qsa_parallel(
            query, key_cache, page_table, token_to_req, query_positions, sequence_lengths,
            max_visible_groups=max_visible_groups, row_sequence_lengths=row_sequence_lengths, tile=64,
            main_page_metadata=main_page_metadata,
        )
    main_page_args = _main_page_kernel_args(main_page_metadata, query)
    bounds = sequence_lengths if row_sequence_lengths is None else row_sequence_lengths
    chunk = min(2048, max(512, triton.next_power_of_2(max_visible_groups)))
    output = torch.empty((rows, 2051), dtype=torch.int32, device=query.device)
    with torch.cuda.device(query.device):
        packed_mmac = gfx936 and rows == 128
        natural_load = gfx936 and not packed_mmac
        _qsa_select_score_expand[(rows,)](
            query, key_cache, page_table, token_to_req, query_positions, sequence_lengths, bounds,
            output, page_table.shape[0], page_table.shape[1], key_cache.shape[0],
            query.stride(0), query.stride(1), key_cache.stride(0), key_cache.stride(1),
            page_table.stride(0), bounds.stride(0), 64, chunk, deterministic,
            row_sequence_lengths is not None, natural_load, packed_mmac, *main_page_args,
            num_warps=4, matrix_instr_nonkdim=16,
            kpack=2 if packed_mmac else 1, enable_fp_fusion=False,
            **({"debug": True} if main_page_args else {}),
        )
    return output
