"""Per-row deterministic TopK selection and masked token expansion."""

import torch
import triton
import triton.language as tl


@triton.jit
def _store_main_page_table(req_to_token, row_requests, page_table, row, LAYOUT: tl.constexpr):
    req_count: tl.constexpr = LAYOUT[0]
    page_count: tl.constexpr = LAYOUT[1]
    row_stride: tl.constexpr = LAYOUT[2]
    token_stride: tl.constexpr = LAYOUT[3]
    block: tl.constexpr = LAYOUT[4]
    request = tl.load(row_requests + row).to(tl.int64)
    request = tl.where(request < 0, request + req_count, request)
    valid = (request >= 0) & (request < req_count)
    tl.device_assert(valid, "main KV request index is out of bounds")
    column = tl.arange(0, block)
    token_slot = tl.load(
        req_to_token + request * row_stride + column.to(tl.int64) * (64 * token_stride),
        valid & (column < page_count), other=0,
    )
    tl.store(page_table + row.to(tl.int64) * page_count + column,
             token_slot.to(tl.int32) >> 6, valid & (column < page_count))


def _main_page_kernel_args(main_page_metadata, query):
    if main_page_metadata is None:
        return ()
    req_to_token, row_requests, output = main_page_metadata
    rows = query.shape[0]
    if (req_to_token.ndim != 2 or not all(req_to_token.shape)
            or req_to_token.dtype != torch.int32 or req_to_token.device != query.device):
        raise ValueError("expected a nonempty int32 req_to_token matrix on the query device")
    if (row_requests.shape != (rows,) or row_requests.dtype != torch.int32
            or row_requests.device != query.device or not row_requests.is_contiguous()):
        raise ValueError("expected contiguous int32 main KV request indices [M] on the query device")
    page_count = triton.cdiv(req_to_token.shape[1], 64)
    if (output.shape != (rows, page_count) or output.device != query.device
            or output.dtype != torch.int32 or not output.is_contiguous()):
        raise ValueError("expected a contiguous int32 main KV page table [M, ceil(width / 64)]")
    layout = (req_to_token.shape[0], page_count, *req_to_token.stride(),
              triton.next_power_of_2(page_count))
    return req_to_token, row_requests, output, layout


@triton.jit
def _row_info(requests, positions, lengths, row, num_requests, table_width):
    req = tl.load(requests + row)
    valid = (req >= 0) & (req < num_requests)
    length = tl.maximum(0, tl.load(lengths + req, valid, other=0))
    pos = tl.load(positions + row)
    causal = tl.maximum(0, tl.minimum(pos, length.to(tl.int64) - 1) + 1).to(tl.int32)
    return req, causal, tl.minimum(causal // 4, table_width * 16)


@triton.jit
def _write_groups(out, groups, tail, limit, MASK_ROW: tl.constexpr):
    rank = tl.arange(0, 512)
    lane = tl.arange(0, 4)
    token = tl.where(groups[:, None] >= 0, groups[:, None] * 4 + 3 - lane[None, :], -1)
    if MASK_ROW:
        token = tl.where(token >= limit, -1, token)
    tl.store(out + tail + rank[:, None] * 4 + lane[None, :], token)


@triton.jit
def _write_top512(out, scores, count, tail, limit, MASK_ROW: tl.constexpr, BLOCK: tl.constexpr):
    # Sorting just the 32-bit score gives the cutoff. Process IDs in descending
    # order so ties at that score have exactly the native deterministic priority.
    group = BLOCK - 1 - tl.arange(0, BLOCK)
    bits = tl.load(scores + group, group < count, other=0).to(tl.uint32, bitcast=True)
    order = tl.sort(bits, descending=True)
    cutoff = tl.sum(tl.gather(order, tl.full((1,), 511, tl.int32), 0), 0)
    strict = (group < count) & (bits > cutoff)
    tied = (group < count) & (bits == cutoff)
    quota = 512 - tl.sum(strict.to(tl.int32), 0)
    keep = strict | (tied & (tl.cumsum(tied.to(tl.int32), 0) <= quota))
    slot = tl.cumsum(keep.to(tl.int32), 0) - 1
    lane = tl.arange(0, 4)
    token = group[:, None] * 4 + 3 - lane[None, :]
    if MASK_ROW:
        token = tl.where(token >= limit, -1, token)
    tl.store(out + tail + slot[:, None] * 4 + lane[None, :], token, keep[:, None])


@triton.jit
def _large_top512(scores, count, BLOCK: tl.constexpr):
    rank = tl.arange(0, 512)
    col = tl.arange(0, BLOCK)
    winners = tl.full((512,), 0, tl.uint64)
    for start in range(0, count, BLOCK):
        group = start + col
        bits = tl.load(scores + group, group < count, other=0).to(tl.uint32, bitcast=True)
        packed = (bits.to(tl.uint64) << 32) | (group + 1).to(tl.uint64)
        packed = tl.where(group < count, packed, 0)
        best = tl.gather(tl.sort(packed, descending=True), rank, 0)
        if start == 0:
            winners = best
        else:
            joined = tl.reshape(tl.join(winners, best), (1024,))
            winners = tl.gather(tl.sort(joined, descending=True), rank, 0)
    return tl.sort((winners & 0xffffffff).to(tl.int32) - 1, descending=True)


@triton.jit
def _top512_expand_mask(scores, requests, positions, lengths, row_lengths, output,
                        num_requests, table_width, score_stride, row_len_stride,
                        MASK_ROW: tl.constexpr, main_req_to_token=None, main_row_requests=None,
                        main_pages=None, MAIN_LAYOUT: tl.constexpr = None):
    row = tl.program_id(0)
    _, causal, count = _row_info(requests, positions, lengths, row, num_requests, table_width)
    score_row = scores + row.to(tl.int64) * score_stride
    out = output + row.to(tl.int64) * 2051
    rank = tl.arange(0, 512)
    lane = tl.arange(0, 4)
    tail = causal % 4
    limit = 0
    if MASK_ROW:
        limit = tl.load(row_lengths + row * row_len_stride)
    if count <= 512:
        groups = tl.where(rank < count, count - 1 - rank, -1)
        _write_groups(out, groups, tail, limit, MASK_ROW)
    elif count <= 2048:
        _write_top512(out, score_row, count, tail, limit, MASK_ROW, 2048)
    else:
        groups = _large_top512(score_row, count, 2048)
        _write_groups(out, groups, tail, limit, MASK_ROW)
    tail_token = causal - 1 - lane
    if MASK_ROW:
        tail_token = tl.where(tail_token >= limit, -1, tail_token)
    tl.store(out + lane, tail_token, lane < tail)
    tl.store(out + 2048 + lane, -1, (lane >= tail) & (lane < 3))
    if MAIN_LAYOUT is not None:
        _store_main_page_table(main_req_to_token, main_row_requests, main_pages, row, MAIN_LAYOUT)


def _buffer(tensor, reference, shape, name):
    if tensor is None:
        return torch.empty(shape, device=reference.device, dtype=torch.int32)
    if (tensor.device != reference.device or tensor.dtype != torch.int32
            or tensor.shape != shape or not tensor.is_contiguous()):
        raise ValueError(f"{name} must be contiguous int32 with shape {shape} on the query device")
    return tensor
