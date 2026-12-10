from typing import NamedTuple

import torch
import triton
import triton.language as tl

from hcu_sglang.utils.detection import get_gcn_arch

from .qwen4_kv_fp4_e5m2 import _cache_inverse_scales, _encode_fp4_e5m2
from .qwen4_main_qkvg_prep import _main_norm_mrope, _main_q_gate
from .qwen4_qkvg_qsa import PACKED_WIDTH, QKVG_WIDTH
from .qwen4_qsa_mrope_ring import (
    _normalize_and_rotate,
    _qsa_chain_key_row,
    _qsa_verify_request,
    _validate_qsa_verify,
)


class Qwen4VerifyAttention(NamedTuple):
    query: torch.Tensor
    gate: torch.Tensor
    key: torch.Tensor
    value: torch.Tensor
    index_query: torch.Tensor


@triton.jit
def _store_main_kv(
    encoded, destination, locations, row, location_stride, capacity, direct_write: tl.constexpr,
):
    columns = tl.arange(0, 256)
    if direct_write:
        slot = tl.load(locations + row * location_stride).to(tl.int64)
        in_range = (slot >= 0) & (slot < capacity)
        tl.device_assert(in_range, "Qwen4 main KV write location is outside the cache")
        tl.store(destination + slot * 256 + columns, tl.reshape(encoded, (256,)), in_range & (slot != 0))
    else:
        tl.store(destination + row * 256 + columns, tl.reshape(encoded, (256,)))


@triton.jit
def _qwen4_verify_attention(
    projected, positions, cos_sin, main_q_weight, main_k_weight,
    qsa_q_weight, qsa_k_weight, state_slots, group_slots, write_slots,
    key_ring, rope_ring, compressed_k, query, gate, key, value, index_query,
    row_stride, pos_axis_stride, pos_row_stride, cos_rows, ring_size, compressed_size,
    main_eps, qsa_eps, main_width: tl.constexpr,
    k_inverse: tl.constexpr, v_inverse: tl.constexpr,
    locations, location_stride, kv_capacity, direct_write: tl.constexpr,
    offsets, request_width, total_rows, ring_stride: tl.constexpr,
    ragged: tl.constexpr, four_row_plan: tl.constexpr,
):
    if four_row_plan:
        request = tl.program_id(0)
        task = tl.program_id(1)
        first_row = request * 4
        row = first_row + tl.where(task < 32, task // 8,
                                   tl.where(task < 36, task - 32, task - 36))
        main_query = task < 32
        main_key = task < 36
        main_value = task < 40
        head = task % 8
    else:
        request = tl.program_id(1)
        work = tl.program_id(0)
        offset = work // 15
        task = work % 15
        if ragged:
            first_row = tl.load(offsets + request).to(tl.int64)
            end = tl.load(offsets + request + 1).to(tl.int64)
            valid_span = ((first_row >= 0) & (end <= total_rows)
                          & ((request > 0) | (first_row == 0))
                          & ((request + 1 < tl.num_programs(1)) | (end == total_rows))
                          & (end >= first_row + 4) & (end - first_row <= request_width))
            tl.device_assert(valid_span, "invalid Qwen4 VERIFY request offsets")
            if (offset >= end - first_row) | ~valid_span:
                return
        else:
            first_row = request * request_width
        row = first_row + offset
        main_query = task < 8
        main_key = task == 8
        main_value = task == 9
        head = task
    columns = tl.arange(0, 256)
    if main_query:
        main_q, main_gate = _main_q_gate(
            projected + row * row_stride, main_q_weight, cos_sin, positions,
            row, head, pos_axis_stride, pos_row_stride, main_eps,
        )
        output_offset = (row * 8 + head) * 256 + columns
        tl.store(query + output_offset, main_q)
        tl.store(gate + output_offset, main_gate)
    elif main_key:
        rotated = _main_norm_mrope(
            projected + row * row_stride + 4096, main_k_weight, cos_sin, positions,
            row, pos_axis_stride, pos_row_stride, main_eps,
        )
        encoded = _encode_fp4_e5m2(tl.reshape(rotated, (16, 16)), k_inverse, k_inverse != 1.0)
        _store_main_kv(encoded, key, locations, row, location_stride, kv_capacity, direct_write)
    elif main_value:
        raw = tl.load(projected + row * row_stride + 4352 + columns)
        encoded = _encode_fp4_e5m2(tl.reshape(raw, (16, 16)), v_inverse, v_inverse != 1.0)
        _store_main_kv(encoded, value, locations, row, location_stride, kv_capacity, direct_write)
    elif four_row_plan:
        _qsa_verify_request(
            projected + main_width, positions, cos_sin, qsa_q_weight, qsa_k_weight,
            state_slots, group_slots, write_slots, key_ring, rope_ring, compressed_k, index_query,
            row_stride, pos_axis_stride, pos_row_stride, cos_rows, ring_size,
            compressed_size, qsa_eps, request, task - 40,
        )
    elif task < 14:
        index_head = task - 10
        channels = tl.arange(0, 128)
        x = tl.load(projected + row * row_stride + main_width + index_head * 128 + channels)
        position = positions + row * pos_row_stride
        rotated = _normalize_and_rotate(
            x, qsa_q_weight, cos_sin, tl.load(position), tl.load(position + pos_axis_stride),
            tl.load(position + 2 * pos_axis_stride), cos_rows, qsa_eps,
        )
        tl.store(index_query + (row * 4 + index_head) * 128 + channels, rotated)
    else:
        _qsa_chain_key_row(
            projected + main_width, positions, cos_sin, qsa_k_weight, state_slots,
            group_slots, write_slots, key_ring, rope_ring, compressed_k, row_stride,
            pos_axis_stride, pos_row_stride, cos_rows, ring_size, compressed_size,
            qsa_eps, row, offset, ring_stride,
        )


def prepare_qwen4_verify(
    projected: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    main_q_norm_weight: torch.Tensor,
    main_k_norm_weight: torch.Tensor,
    qsa_q_norm_weight: torch.Tensor,
    qsa_k_norm_weight: torch.Tensor,
    state_slots: torch.Tensor,
    group_slots: torch.Tensor,
    write_slots: torch.Tensor,
    key_ring: torch.Tensor,
    rope_ring: torch.Tensor,
    compressed_k: torch.Tensor,
    *,
    main_eps: float = 1e-6,
    qsa_eps: float = 1e-6,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    out_cache_loc: torch.Tensor | None = None,
    key_cache: torch.Tensor | None = None,
    value_cache: torch.Tensor | None = None,
    tokens_per_request: int = 4,
    row_offsets: torch.Tensor | None = None,
    ring_stride: int = 8,
    schedule: str = "auto",
) -> Qwen4VerifyAttention:
    """Prepare Qwen4-35B TP2 VERIFY attention from one packed projection.

    The input contains native QKVG columns followed by QSA index Q/K.
    Positions and slots follow a linear (EAGLE topk=1) VERIFY chain.
    With row_offsets, contiguous GPU prefix sums [B+1] partition packed
    rows into consecutive request spans, each of length 4..tokens_per_request.
    Without offsets all requests have exactly tokens_per_request rows.
    ring_stride is the pool's physical per-request ring width, including
    the unused request-zero ring, and covers this chain plus three history slots.
    The four_row schedule uses the original fixed four-row, eight-slot
    plan. The linear schedule processes each chain row independently.
    Auto uses linear on gfx936 for 1..128 uniform four-token requests with
    an eight-slot ring. Other devices and batch sizes retain four_row for
    that layout. Variable-length layouts always use linear.
    The slot metadata refers to disjoint live rings and compressed slots.
    The three QSA caches are updated in place.

    Supply all three main cache arguments to scatter directly to distinct
    live slots of the layer's contiguous NHD E5M2 caches. Out-cache slot
    zero may repeat for Graph padding and is skipped. In this mode the
    returned key and value are the supplied caches, including for uint8
    backing tensors. Otherwise the returned key and value are token rows.
    """
    if type(tokens_per_request) is not int or not 4 <= tokens_per_request <= 16:
        raise ValueError("tokens_per_request must be an integer in [4,16]")
    if (type(ring_stride) is not int or ring_stride < tokens_per_request + 3
            or ring_stride & (ring_stride - 1)):
        raise ValueError("ring_stride must be a power of two covering tokens_per_request + 3")
    if schedule not in ("auto", "linear", "four_row"):
        raise ValueError("schedule must be auto, linear or four_row")
    supports_four_row = row_offsets is None and tokens_per_request == 4 and ring_stride == 8
    if schedule == "four_row" and not supports_four_row:
        raise ValueError("four_row needs uniform four-token requests and an eight-slot ring")
    _validate_qsa_verify(
        projected, positions, cos_sin_cache, qsa_q_norm_weight, qsa_k_norm_weight,
        state_slots, group_slots, write_slots, key_ring, rope_ring, compressed_k, width=PACKED_WIDTH,
        four_row_layout=supports_four_row, ring_stride=ring_stride,
    )
    for weight in (main_q_norm_weight, main_k_norm_weight):
        if weight.device != projected.device or weight.shape != (256,) or not weight.is_contiguous():
            raise ValueError("expected contiguous main attention norm weights [256] on the input device")
        if weight.dtype not in (torch.bfloat16, torch.float32):
            raise TypeError("main attention norm weights must be BF16 or FP32")
    k_inverse, v_inverse = _cache_inverse_scales(k_scale, v_scale)

    rows = projected.shape[0]
    if row_offsets is None:
        requests, remainder = divmod(rows, tokens_per_request)
        if remainder:
            raise ValueError("uniform request width must divide the projected row count")
    else:
        if (row_offsets.ndim != 1 or row_offsets.numel() < 1 or not row_offsets.is_contiguous()
                or row_offsets.device != projected.device
                or row_offsets.dtype not in (torch.int32, torch.int64)):
            raise ValueError("expected contiguous GPU int32 or int64 row_offsets [B+1]")
        requests = row_offsets.numel() - 1
        if not requests * 4 <= rows <= requests * tokens_per_request:
            raise ValueError("row count is incompatible with the number of VERIFY requests")
    four_row_plan = supports_four_row and schedule != "linear"
    if four_row_plan and schedule == "auto" and 1 <= requests <= 128:
        four_row_plan = get_gcn_arch(projected.device.index).split(":", 1)[0] != "gfx936"
    direct_write = any(tensor is not None for tensor in (out_cache_loc, key_cache, value_cache))
    if direct_write:
        if out_cache_loc is None or key_cache is None or value_cache is None:
            raise ValueError("out_cache_loc, key_cache and value_cache must be supplied together")
        if out_cache_loc.device != projected.device or out_cache_loc.shape != (rows,):
            raise ValueError("expected out_cache_loc [M] on the projection device")
        if out_cache_loc.dtype not in (torch.int32, torch.int64):
            raise TypeError("out_cache_loc must be int32 or int64")
        if key_cache.shape != value_cache.shape or key_cache.ndim != 3 or key_cache.shape[1:] != (1, 256):
            raise ValueError("expected matching NHD main caches [capacity,1,256]")
        if key_cache.shape[0] == 0:
            raise ValueError("the KV cache must contain its reserved padding slot")
        for buffer in (key_cache, value_cache):
            if buffer.device != projected.device or not buffer.is_contiguous():
                raise ValueError("main KV caches must be contiguous on the projection device")
            if buffer.dtype not in (torch.float8_e5m2, torch.uint8):
                raise TypeError("main KV caches must be E5M2 or its uint8 backing storage")
        key = key_cache
        value = value_cache
        locations = out_cache_loc
    else:
        key = projected.new_empty((rows, 1, 256), dtype=torch.float8_e5m2)
        value = torch.empty_like(key)
        locations = write_slots

    query = projected.new_empty((rows, 8, 256))
    gate = projected.new_empty((rows, 2048))
    index_query = projected.new_empty((rows, 4, 128))
    if rows:
        with torch.cuda.device(projected.device):
            grid = (requests, 57) if four_row_plan else (tokens_per_request * 15, requests)
            _qwen4_verify_attention[grid](
                projected, positions, cos_sin_cache, main_q_norm_weight, main_k_norm_weight,
                qsa_q_norm_weight, qsa_k_norm_weight, state_slots, group_slots, write_slots,
                key_ring, rope_ring, compressed_k, query, gate,
                key.view(torch.float8_e5m2), value.view(torch.float8_e5m2), index_query,
                projected.stride(0), positions.stride(0), positions.stride(1),
                cos_sin_cache.shape[0], key_ring.shape[0], compressed_k.shape[0],
                main_eps, qsa_eps, QKVG_WIDTH, k_inverse, v_inverse,
                locations, locations.stride(0), key.shape[0], direct_write,
                state_slots if row_offsets is None else row_offsets, tokens_per_request,
                rows, ring_stride, row_offsets is not None, four_row_plan,
                num_warps=4, enable_fp_fusion=False, debug=direct_write or row_offsets is not None,
            )
    return Qwen4VerifyAttention(query, gate, key, value, index_query)
