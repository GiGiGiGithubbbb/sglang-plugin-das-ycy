import torch
import triton
import triton.language as tl


@triton.jit
def _normalize_and_rotate(x, weight, cos_sin, pos0, pos1, pos2, cos_rows, eps):
    col = tl.arange(0, 128)
    x = x.to(tl.float32)
    variance = tl.sum(x * x, axis=0) * (1.0 / 128.0)
    inv_rms = 1.0 / tl.sqrt(variance + eps)
    weights = tl.load(weight + col).to(tl.float32)
    normalized = (x * inv_rms * (1.0 + weights)).to(tl.bfloat16)

    pair = col % 32
    axis = pair % 3
    pos = tl.where(axis == 0, pos0, tl.where(axis == 1, pos1, pos2))
    rotary = col < 64
    mask = rotary & (pos >= 0) & (pos < cos_rows)
    cos = tl.load(cos_sin + pos * 64 + pair, mask, other=0).to(tl.bfloat16)
    sin = tl.load(cos_sin + pos * 64 + pair + 32, mask, other=0).to(tl.bfloat16)
    partner = tl.gather(normalized, col ^ 32, axis=0)
    a = (normalized.to(tl.float32) * cos.to(tl.float32)).to(tl.bfloat16)
    b = (partner.to(tl.float32) * sin.to(tl.float32)).to(tl.bfloat16)
    af, bf = a.to(tl.float32), b.to(tl.float32)
    rotated = tl.where(col < 32, af - bf, af + bf).to(tl.bfloat16)
    return tl.where(rotary, rotated, normalized)


@triton.jit
def _qsa_verify_request(
    qk, positions, cos_sin, q_norm_weight, k_norm_weight,
    state_slots, group_slots, write_slots, key_ring, rope_ring, compressed_k, q_out,
    qk_stride, pos_axis_stride, pos_row_stride, cos_rows, ring_size, compressed_size, eps,
    request, task,
):
    first_row = request * 4
    col = tl.arange(0, 128)
    if task < 16:
        row = first_row + task // 4
        head = task % 4
        query = tl.load(qk + row * qk_stride + head * 128 + col)
        position = positions + row * pos_row_stride
        actual = _normalize_and_rotate(
            query, q_norm_weight, cos_sin,
            tl.load(position), tl.load(position + pos_axis_stride),
            tl.load(position + 2 * pos_axis_stride), cos_rows, eps,
        )
        tl.store(q_out + (row * 4 + head) * 128 + col, actual)
    else:
        candidate = tl.arange(0, 4)
        slots = tl.load(state_slots + first_row + candidate)
        destinations = tl.load(write_slots + first_row + candidate)
        boundary = tl.max(tl.where((destinations > 0) & (destinations < compressed_size),
                                   candidate, -1), axis=0)
        if boundary >= 0:
            row = first_row + boundary
            summed = tl.full((128,), 0.0, tl.float32)
            pos0 = tl.full((), 0, tl.int64)
            pos1 = tl.full((), 0, tl.int64)
            pos2 = tl.full((), 0, tl.int64)
            for member in tl.static_range(4):
                slot = tl.load(group_slots + row * 4 + member)
                new_index = tl.max(tl.where(slots == slot, candidate, -1), axis=0)
                if new_index >= 0:
                    raw_row = first_row + new_index
                    key = tl.load(qk + raw_row * qk_stride + 512 + col)
                    if member == 0:
                        position = positions + raw_row * pos_row_stride
                        pos0 = tl.load(position)
                        pos1 = tl.load(position + pos_axis_stride)
                        pos2 = tl.load(position + 2 * pos_axis_stride)
                else:
                    key = tl.load(key_ring + slot * 128 + col,
                                  (slot >= 8) & (slot < ring_size), other=0)
                    if member == 0:
                        position = rope_ring + slot * 3
                        valid = (slot >= 8) & (slot < ring_size)
                        pos0 = tl.load(position, valid, other=0)
                        pos1 = tl.load(position + 1, valid, other=0)
                        pos2 = tl.load(position + 2, valid, other=0)
                summed = summed + key.to(tl.float32)
            pooled = (summed * 0.25).to(tl.bfloat16)
            compressed = _normalize_and_rotate(
                pooled, k_norm_weight, cos_sin, pos0, pos1, pos2, cos_rows, eps,
            )
            destination = tl.load(write_slots + row)
            tl.store(compressed_k + destination * 128 + col, compressed)

        for offset in tl.static_range(4):
            row = first_row + offset
            slot = tl.load(state_slots + row)
            valid = (slot >= 8) & (slot < ring_size)
            raw = tl.load(qk + row * qk_stride + 512 + col)
            tl.store(key_ring + slot * 128 + col, raw, valid)
            position = positions + row * pos_row_stride
            tl.store(rope_ring + slot * 3, tl.load(position), valid)
            tl.store(rope_ring + slot * 3 + 1, tl.load(position + pos_axis_stride), valid)
            tl.store(rope_ring + slot * 3 + 2, tl.load(position + 2 * pos_axis_stride), valid)


@triton.jit
def _qsa_chain_key_row(
    index_qk, positions, cos_sin, k_weight, state_slots, group_slots, write_slots,
    key_ring, rope_ring, compressed_k, row_stride, pos_axis_stride, pos_row_stride,
    cos_rows, ring_size, compressed_size, eps, row, offset, ring_stride: tl.constexpr,
):
    col = tl.arange(0, 128)
    slot = tl.load(state_slots + row)
    live = (slot >= ring_stride) & (slot < ring_size)
    position = positions + row * pos_row_stride
    raw = tl.load(index_qk + row * row_stride + 512 + col)
    tl.store(key_ring + slot.to(tl.int64) * 128 + col, raw, live)
    for axis in tl.static_range(3):
        tl.store(rope_ring + slot.to(tl.int64) * 3 + axis,
                 tl.load(position + axis * pos_axis_stride), live)

    destination = tl.load(write_slots + row)
    if live & (destination > 0) & (destination < compressed_size):
        # On a linear verify chain these four members end at the current
        # row. Read in-batch members from the projection, never relying on
        # visibility of a neighbouring CTA's pending-ring writes. The ring
        # contract leaves three untouched slots for pre-batch history.
        first_slot = tl.load(group_slots + row * 4).to(tl.int64)
        if offset >= 3:
            source = positions + (row - 3) * pos_row_stride
            pos0 = tl.load(source)
            pos1 = tl.load(source + pos_axis_stride)
            pos2 = tl.load(source + 2 * pos_axis_stride)
        else:
            source = rope_ring + first_slot * 3
            valid = (first_slot >= ring_stride) & (first_slot < ring_size)
            pos0 = tl.load(source, valid, other=0)
            pos1 = tl.load(source + 1, valid, other=0)
            pos2 = tl.load(source + 2, valid, other=0)
        summed = tl.full((128,), 0.0, tl.float32)
        for member in tl.static_range(4):
            if offset + member >= 3:
                source_row = row + member - 3
                key = tl.load(index_qk + source_row * row_stride + 512 + col)
            else:
                history = tl.load(group_slots + row * 4 + member).to(tl.int64)
                key = tl.load(key_ring + history * 128 + col,
                              (history >= ring_stride) & (history < ring_size), other=0)
            summed = summed + key.to(tl.float32)
        pooled = (summed * 0.25).to(tl.bfloat16)
        compressed = _normalize_and_rotate(pooled, k_weight, cos_sin, pos0, pos1, pos2,
                                           cos_rows, eps)
        tl.store(compressed_k + destination.to(tl.int64) * 128 + col, compressed)


@triton.jit
def _qsa_verify_mrope_ring(
    qk, positions, cos_sin, q_norm_weight, k_norm_weight,
    state_slots, group_slots, write_slots, key_ring, rope_ring, compressed_k, q_out,
    qk_stride, pos_axis_stride, pos_row_stride, cos_rows, ring_size, compressed_size, eps,
):
    _qsa_verify_request(
        qk, positions, cos_sin, q_norm_weight, k_norm_weight,
        state_slots, group_slots, write_slots, key_ring, rope_ring, compressed_k, q_out,
        qk_stride, pos_axis_stride, pos_row_stride, cos_rows, ring_size, compressed_size, eps,
        tl.program_id(0), tl.program_id(1),
    )


def _validate_qsa_verify(
    qk: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    q_norm_weight: torch.Tensor,
    k_norm_weight: torch.Tensor,
    state_slots: torch.Tensor,
    group_slots: torch.Tensor,
    write_slots: torch.Tensor,
    key_ring: torch.Tensor,
    rope_ring: torch.Tensor,
    compressed_k: torch.Tensor,
    *,
    width: int,
    four_row_layout: bool = True,
    ring_stride: int = 8,
) -> None:
    if qk.ndim != 2 or qk.shape[1] != width or qk.stride(1) != 1:
        raise ValueError(f"expected contiguous columns in [M,{width}]")
    if four_row_layout and qk.shape[0] % 4:
        raise ValueError("expected four rows per request")
    rows = qk.shape[0]
    if positions.shape != (3, rows) or positions.dtype != torch.int64:
        raise ValueError("expected int64 MRoPE coordinates [3,M]")
    if cos_sin_cache.ndim != 2 or cos_sin_cache.shape[1] != 64:
        raise ValueError("expected the FP32 MRoPE cache [P,64]")
    if cos_sin_cache.dtype != torch.float32 or not cos_sin_cache.is_contiguous():
        raise ValueError("MRoPE cache must be contiguous FP32")
    if not qk.is_cuda or any(
        tensor.device != qk.device for tensor in (
            positions, cos_sin_cache, q_norm_weight, k_norm_weight, state_slots,
            group_slots, write_slots, key_ring, rope_ring, compressed_k,
        )
    ):
        raise ValueError("all tensors must be on the same GPU")
    for weight in (q_norm_weight, k_norm_weight):
        if weight.shape != (128,) or weight.dtype not in (torch.bfloat16, torch.float32):
            raise ValueError("expected BF16 or FP32 Gemma RMSNorm weights [128]")
        if not weight.is_contiguous():
            raise ValueError("norm weights must be contiguous")
    for slots, shape in ((state_slots, (rows,)), (group_slots, (rows, 4)), (write_slots, (rows,))):
        if slots.shape != shape or slots.dtype not in (torch.int32, torch.int64):
            raise ValueError("slot metadata must match [M], [M,4], [M]")
        if not slots.is_contiguous():
            raise ValueError("slot metadata must be contiguous")
    for buffer in (key_ring, compressed_k):
        if buffer.ndim != 3 or buffer.shape[1:] != (1, 128) or not buffer.is_contiguous():
            raise ValueError("expected contiguous index caches [capacity,1,128]")
    if qk.dtype != torch.bfloat16 or key_ring.dtype != qk.dtype or compressed_k.dtype != qk.dtype:
        raise TypeError("QSA projection and index caches must be BF16")
    if key_ring.shape[0] % ring_stride or key_ring.shape[0] < ring_stride:
        raise ValueError("pending index K capacity must contain complete per-request rings")
    if rope_ring.shape != (key_ring.shape[0], 3) or rope_ring.dtype != torch.int64:
        raise ValueError("expected an int64 coordinate for each axis in every ring slot")
    if not rope_ring.is_contiguous():
        raise ValueError("coordinate ring must be contiguous")


def prepare_qsa_verify(
    qk: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    q_norm_weight: torch.Tensor,
    k_norm_weight: torch.Tensor,
    state_slots: torch.Tensor,
    group_slots: torch.Tensor,
    write_slots: torch.Tensor,
    key_ring: torch.Tensor,
    rope_ring: torch.Tensor,
    compressed_k: torch.Tensor,
    *,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Run QSA index preparation for the four-row VERIFY plan and eight-slot ring.

    Each block of four input rows is one request with at most one populated
    compressed destination. Real requests must own disjoint pending rings
    and compressed destinations. Padding and compressed slot zero are inert.
    """
    _validate_qsa_verify(
        qk, positions, cos_sin_cache, q_norm_weight, k_norm_weight, state_slots,
        group_slots, write_slots, key_ring, rope_ring, compressed_k, width=640,
    )
    rows = qk.shape[0]
    out = torch.empty((rows, 4, 128), dtype=qk.dtype, device=qk.device)
    if rows:
        with torch.cuda.device(qk.device):
            _qsa_verify_mrope_ring[(rows // 4, 17)](
                qk, positions, cos_sin_cache, q_norm_weight, k_norm_weight,
                state_slots, group_slots, write_slots, key_ring, rope_ring, compressed_k, out,
                qk.stride(0), positions.stride(0), positions.stride(1),
                cos_sin_cache.shape[0], key_ring.shape[0], compressed_k.shape[0], eps,
                num_warps=4,
            )
    return out
