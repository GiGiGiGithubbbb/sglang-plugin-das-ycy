import triton
import triton.language as tl


@triton.jit
def _main_norm_mrope(
    src, weight, cos_sin_cache, positions, row, pos_axis_stride, pos_row_stride,
    eps: tl.constexpr,
):
    cols = tl.arange(0, 256)
    x = tl.load(src + cols).to(tl.float32)
    w = tl.load(weight + cols).to(tl.float32)
    squared_sum = tl.sum(x * x, axis=0)
    inv_rms = tl.rsqrt(tl.fma(squared_sum, 1.0 / 256.0, eps))
    normalized = (x * inv_rms * (w + 1.0)).to(tl.bfloat16)

    pair = cols % 32
    rotary = cols < 64
    pos = tl.load(
        positions + (pair % 3) * pos_axis_stride + row * pos_row_stride,
        mask=rotary,
        other=0,
    )
    cos = tl.load(cos_sin_cache + pos.to(tl.int64) * 64 + pair, mask=rotary, other=0).to(tl.float32)
    sin = tl.load(cos_sin_cache + pos.to(tl.int64) * 64 + pair + 32, mask=rotary, other=0).to(tl.float32)
    paired = tl.gather(normalized, cols ^ 32, axis=0).to(tl.float32)
    cos_product = normalized.to(tl.float32) * cos
    sin_product = paired * sin
    rotated = tl.where(cols < 32, cos_product - sin_product, cos_product + sin_product)
    rotated = rotated.to(tl.bfloat16)
    return tl.where(rotary, rotated, normalized)


@triton.jit
def _main_q_gate(
    row_base, weight, cos_sin_cache, positions, row, head, pos_axis_stride, pos_row_stride,
    eps: tl.constexpr,
):
    src = row_base + head * 512
    query = _main_norm_mrope(
        src, weight, cos_sin_cache, positions, row, pos_axis_stride, pos_row_stride, eps
    )
    gate = tl.load(src + 256 + tl.arange(0, 256))
    return query, gate
