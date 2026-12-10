"""Compute four queries' QSA scores in the sixteen columns of one BF16 MMAC."""

import torch
import triton
import triton.language as tl

from .qwen4_qsa_parallel import _buffer, _main_page_kernel_args, _top512_expand_mask
from .qwen4_qsa_selector import _score_key_tile


@triton.jit
def _four_query_tile(q, keys, pages, counts, row_ids, start, scores, score_stride,
                     cache_page_stride, cache_token_stride, TILE: tl.constexpr):
    offset = tl.arange(0, TILE)
    group = start + offset
    page = tl.gather(pages, offset // 16, 0)
    lane = tl.arange(0, 128)
    k = tl.load(keys + page.to(tl.int64)[:, None] * cache_page_stride
                + (offset % 16)[:, None] * cache_token_stride + lane[None, :],
                page[:, None] >= 0, other=0.0)
    partial = tl.maximum(tl.dot(k, q, out_dtype=tl.float32), 0.0)
    # Flatten key/query pairs, preserving the native head addition tree.
    even, odd = tl.split(tl.reshape(partial, (TILE * 4, 2, 2)))
    left, right = tl.split(even + odd)
    score = tl.trans(tl.reshape((left + right) * 0.0883883461356163, (TILE, 4)))
    bits = score.to(tl.uint32, bitcast=True) + 1
    bits = tl.where(page[None, :] >= 0, bits, 0).to(tl.int32, bitcast=True)
    live = (counts[:, None] > 512) & (group[None, :] < counts[:, None])
    tl.store(scores + row_ids.to(tl.int64)[:, None] * score_stride + group[None, :], bits, live)


@triton.jit
def _grouped_score(query, keys, page_table, requests, positions, lengths, scores,
                   rows, num_requests, table_width, physical_pages,
                   q_row_stride, q_head_stride, cache_page_stride, cache_token_stride,
                   table_stride, score_stride, TILE: tl.constexpr):
    row_base = tl.program_id(1) * 4
    row_lane = tl.arange(0, 4)
    row_ids = row_base + row_lane
    req = tl.load(requests + row_ids, row_ids < rows, other=-1)
    pos = tl.load(positions + row_ids, row_ids < rows, other=-1)
    length = tl.load(lengths + req, (req >= 0) & (req < num_requests), other=0)
    causal = tl.maximum(0, tl.minimum(pos, length.to(tl.int64) - 1) + 1).to(tl.int32)
    counts = tl.minimum(causal // 4, table_width * 16)
    first = tl.program_id(0) * TILE
    upper = tl.max(counts, 0)
    if (upper > 512) & (first < upper):
        col = tl.arange(0, 16)
        channel = tl.arange(0, 128)
        qr = row_base + col // 4
        q = tl.load(query + qr[None, :] * q_row_stride + (col % 4)[None, :] * q_head_stride
                    + channel[:, None], qr[None, :] < rows, other=0.0)
        for start in range(first, upper, tl.num_programs(0) * TILE):
            page_offset = tl.arange(0, TILE // 16)
            page_group = start + page_offset * 16
            active = (counts[:, None] > 512) & (page_group[None, :] < counts[:, None])
            pages = tl.load(page_table + req.to(tl.int64)[:, None] * table_stride
                            + page_group[None, :] // 16, active, other=-1)
            pages = tl.where((pages >= 0) & (pages < physical_pages), pages, -1)
            hi = tl.max(tl.where(active, pages, -1), 0)
            lo = tl.min(tl.where(active, pages, physical_pages), 0)
            # A partial end page may be used by fewer than four query rows.
            # Inactive rows impose no restriction on the physical page.
            different = tl.max(((hi >= 0) & (hi != lo)).to(tl.int32), 0)
            if different == 0:
                _four_query_tile(q, keys, hi, counts, row_ids, start, scores, score_stride,
                                 cache_page_stride, cache_token_stride, TILE)
            else:
                # Rows that cover distinct physical pages have distinct K
                # operands. Issue their original score calculation separately.
                for r in range(4):
                    count = tl.sum(tl.where(row_lane == r, counts, 0), 0)
                    if (count > 512) & (start < count):
                        rid = tl.sum(tl.where(row_lane == r, req, 0), 0)
                        row = row_base + r
                        qr1 = tl.load(query + row * q_row_stride + col[None, :] * q_head_stride
                                      + channel[:, None], col[None, :] < 4, other=0.0)
                        packed = _score_key_tile(qr1, keys, page_table, rid, start, count,
                                                 physical_pages, table_stride, cache_page_stride,
                                                 cache_token_stride, TILE, False, True)
                        group = start + tl.arange(0, TILE)
                        bits = (packed >> 32).to(tl.uint32).to(tl.int32, bitcast=True)
                        tl.store(scores + row.to(tl.int64) * score_stride + group,
                                 bits, group < count)


def select_qwen4_qsa_parallel(
    query, key_cache, page_table, token_to_req, query_positions, sequence_lengths,
    *, max_visible_groups=2048, deterministic=True, row_sequence_lengths=None, tile=32,
    workspace=None, output=None, main_page_metadata=None,
):
    """Use four-query tiles on gfx936 and preserve deterministic descending indices."""
    if not deterministic or tile not in (16, 32, 64):
        raise ValueError("grouped selection requires deterministic order and tile 16, 32 or 64")
    if not isinstance(max_visible_groups, int) or max_visible_groups < 1:
        raise ValueError("max_visible_groups must be a positive integer")
    rows = query.shape[0]
    capacity = page_table.shape[1] * 16
    main_page_args = _main_page_kernel_args(main_page_metadata, query)
    output = _buffer(output, query, (rows, 2051), "output")
    if rows == 0:
        return output
    workspace = _buffer(workspace, query, (rows, capacity), "workspace")
    bounds = sequence_lengths if row_sequence_lengths is None else row_sequence_lengths
    with torch.cuda.device(query.device):
        if capacity > 512:
            grid = (triton.cdiv(min(capacity, max_visible_groups), tile), triton.cdiv(rows, 4))
            _grouped_score[grid](
                query, key_cache, page_table, token_to_req, query_positions, sequence_lengths,
                workspace, rows, page_table.shape[0], page_table.shape[1], key_cache.shape[0],
                query.stride(0), query.stride(1), key_cache.stride(0), key_cache.stride(1),
                page_table.stride(0), capacity, tile,
                num_warps=4, matrix_instr_nonkdim=16, kpack=2, enable_fp_fusion=False,
            )
        _top512_expand_mask[(rows,)](
            workspace, token_to_req, query_positions, sequence_lengths, bounds, output,
            page_table.shape[0], page_table.shape[1], capacity, bounds.stride(0),
            row_sequence_lengths is not None, *main_page_args, num_warps=4,
            **({"debug": True} if main_page_args else {}),
        )
    return output
