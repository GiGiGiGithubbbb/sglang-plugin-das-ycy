import math

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _encode_fp4_e5m2(blocks, inverse_scale, apply_scale: tl.constexpr):
    blocks = blocks.to(tl.float32)
    # Integer max also detects any NaN in a 16-element group.
    magnitude_bits = blocks.to(tl.uint32, bitcast=True) & 0x7FFFFFFF
    amax_bits = tl.max(magnitude_bits, axis=1)
    has_nan = amax_bits > 0x7F800000
    amax = amax_bits.to(tl.float32, bitcast=True)
    scale = tl.clamp(amax * (1.0 / 6.0), 2.0**-9, 448.0)
    scale = scale.to(tl.float8e4nv, fp_downcast_rounding="rtne").to(tl.float32)
    scaled = tl.clamp(tl.div_rn(blocks, scale[:, None]), -6.0, 6.0)
    magnitude = tl.abs(scaled)
    step = tl.where(magnitude < 2.0, 0.5, tl.where(magnitude < 4.0, 1.0, 2.0))
    sign = tl.where(scaled > 0.0, 1.0, tl.where(scaled < 0.0, -1.0, 0.0))
    rounded = libdevice.rint(magnitude / step) * step * sign
    # Match the BF16 result of fake_quant_compressed_kv before KV scaling.
    dequantized = (rounded * scale[:, None]).to(tl.bfloat16)
    if apply_scale:
        dequantized = (dequantized.to(tl.float32) * inverse_scale).to(tl.bfloat16)
    fp32 = dequantized.to(tl.float32)
    encoded = fp32.to(tl.float8e5, fp_downcast_rounding="rtne")
    # gfx936 Triton saturates this cast. PyTorch E5M2 uses signed infinity at overflow.
    bits = encoded.to(tl.uint8, bitcast=True)
    sign_bit = (dequantized.to(tl.uint16, bitcast=True) >> 8) & 0x80
    bits = tl.where(tl.abs(fp32) >= 61440.0, sign_bit | 0x7C, bits)
    # PyTorch's amax propagates a NaN to every result in the group.
    bits = tl.where(has_nan[:, None], 0x7F, bits).to(tl.uint8)
    return bits.to(tl.float8e5, bitcast=True)


@triton.jit
def _qwen4_kv_fp4_e5m2(
    key, value, key_out, value_out, key_stride, value_stride,
    k_inv_scale: tl.constexpr, v_inv_scale: tl.constexpr,
):
    row = tl.program_id(0)
    is_value = tl.program_id(1) != 0
    src = tl.where(is_value, value + row * value_stride, key + row * key_stride)
    dst = tl.where(is_value, value_out, key_out) + row * 256
    offsets = tl.reshape(tl.arange(0, 256), (16, 16))
    encoded = _encode_fp4_e5m2(
        tl.load(src + offsets), tl.where(is_value, v_inv_scale, k_inv_scale),
        k_inv_scale != 1.0 or v_inv_scale != 1.0,
    )
    tl.store(dst + offsets, encoded)


def _cache_inverse_scales(k_scale: float, v_scale: float) -> tuple[float, float]:
    if not all(isinstance(scale, (int, float)) and math.isfinite(scale) and scale > 0
               for scale in (k_scale, v_scale)):
        raise ValueError("K/V cache scales must be positive finite Python scalars")
    return 1.0 / k_scale, 1.0 / v_scale


def quantize_qwen4_kv(
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply the Qwen4 FP4 round trip and encode both local KV tensors as E5M2."""
    if key.shape != value.shape or key.ndim not in (2, 3) or key.shape[-1] != 256:
        raise ValueError("expected equal K/V shapes [M,256] or [M,1,256]")
    if key.ndim == 3 and key.shape[1] != 1:
        raise ValueError("expected one local KV head")
    if key.dtype != torch.bfloat16 or value.dtype != torch.bfloat16:
        raise TypeError("K and V must be BF16")
    if not key.is_cuda or key.device != value.device:
        raise ValueError("K and V must be on the same GPU")
    if key.stride(-1) != 1 or value.stride(-1) != 1:
        raise ValueError("the K/V head dimension must be contiguous")
    k_inv_scale, v_inv_scale = _cache_inverse_scales(k_scale, v_scale)

    key_out = torch.empty(key.shape, dtype=torch.float8_e5m2, device=key.device)
    value_out = torch.empty_like(key_out)
    if key.shape[0]:
        with torch.cuda.device(key.device):
            _qwen4_kv_fp4_e5m2[(key.shape[0], 2)](
                key, value, key_out, value_out, key.stride(0), value.stride(0),
                k_inv_scale, v_inv_scale, num_warps=4, enable_fp_fusion=False,
            )
    return key_out, value_out
