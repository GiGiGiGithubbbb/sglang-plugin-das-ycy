from __future__ import annotations

from typing import Union

import torch
import triton
import triton.language as tl

from hcu_sglang.utils.detection import is_hcu


@triton.jit
def _scaled_fp8_set_kv_buffer_kernel(
    k_ptr,
    v_ptr,
    k_cache_ptr,
    v_cache_ptr,
    indices_ptr,
    n_rows,
    k_src_stride,
    v_src_stride,
    k_scale,
    v_scale,
    size_limit,
    K_ROW_DIM: tl.constexpr,
    V_ROW_DIM: tl.constexpr,
    FP8_MAX: tl.constexpr,
    K_SCALE_IS_DEVICE_TENSOR: tl.constexpr,
    V_SCALE_IS_DEVICE_TENSOR: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Scale, cast to FP8, and scatter K/V in one memory pass."""
    row = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1).to(tl.int64)
    offs = tile * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    loc = tl.load(indices_ptr + row, mask=row < n_rows, other=0).to(tl.int64)
    # Slot zero is the CUDA-graph padding slot, matching store_cache's default
    # reserved_skip_index=0 contract.
    row_valid = (row < n_rows) & (loc > 0) & (loc < size_limit)

    k_mask = row_valid & (offs < K_ROW_DIM)
    k = tl.load(k_ptr + row * k_src_stride + offs, mask=k_mask, other=0.0).to(
        tl.float32
    )
    if K_SCALE_IS_DEVICE_TENSOR:
        k_scale_value = tl.load(k_scale)
    else:
        k_scale_value = k_scale
    k = tl.maximum(-FP8_MAX, tl.minimum(FP8_MAX, k / k_scale_value))
    tl.store(
        k_cache_ptr + loc * K_ROW_DIM + offs,
        k,
        mask=k_mask,
    )

    v_mask = row_valid & (offs < V_ROW_DIM)
    v = tl.load(v_ptr + row * v_src_stride + offs, mask=v_mask, other=0.0).to(
        tl.float32
    )
    if V_SCALE_IS_DEVICE_TENSOR:
        v_scale_value = tl.load(v_scale)
    else:
        v_scale_value = v_scale
    v = tl.maximum(-FP8_MAX, tl.minimum(FP8_MAX, v / v_scale_value))
    tl.store(
        v_cache_ptr + loc * V_ROW_DIM + offs,
        v,
        mask=v_mask,
    )


def _scaled_fp8_set_kv_buffer(
    k: torch.Tensor,
    v: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    indices: torch.Tensor,
    k_scale: Union[float, torch.Tensor],
    v_scale: Union[float, torch.Tensor],
    row_dim: int,
    v_row_dim: int,
    size_limit: int,
) -> None:
    """Fused static-scale FP8 quantization and NHD paged-cache scatter.

    The generic path historically executed ``div_`` and ``to(fp8)`` before the
    scatter, causing three full K/V memory passes per layer and mutating the QKV
    projection views.  Static checkpoint scales need only one read and one
    final-cache write.
    """
    k_flat = k.flatten(1)
    v_flat = v.flatten(1)
    if k_flat.stride(1) != 1 or v_flat.stride(1) != 1:
        raise RuntimeError("scaled FP8 KV store requires contiguous row payloads")
    block = min(1024, triton.next_power_of_2(max(row_dim, v_row_dim)))
    grid = (k_flat.shape[0], triton.cdiv(max(row_dim, v_row_dim), block))
    k_scale_is_device_tensor = isinstance(k_scale, torch.Tensor) and k_scale.is_cuda
    v_scale_is_device_tensor = isinstance(v_scale, torch.Tensor) and v_scale.is_cuda
    k_scale_arg = k_scale if k_scale_is_device_tensor else float(k_scale)
    v_scale_arg = v_scale if v_scale_is_device_tensor else float(v_scale)
    _scaled_fp8_set_kv_buffer_kernel[grid](
        k_flat,
        v_flat,
        k_cache.view(-1, row_dim),
        v_cache.view(-1, v_row_dim),
        indices,
        k_flat.shape[0],
        k_flat.stride(0),
        v_flat.stride(0),
        k_scale_arg,
        v_scale_arg,
        size_limit,
        K_ROW_DIM=row_dim,
        V_ROW_DIM=v_row_dim,
        FP8_MAX=float(torch.finfo(k_cache.dtype).max),
        K_SCALE_IS_DEVICE_TENSOR=k_scale_is_device_tensor,
        V_SCALE_IS_DEVICE_TENSOR=v_scale_is_device_tensor,
        BLOCK=block,
        num_warps=4,
    )


def around_set_kv_buffer(
    original,
    pool,
    layer,
    loc_info,
    cache_k,
    cache_v,
    k_scale=None,
    v_scale=None,
    layer_id_override=None,
    dcp_kv_mask=None,
):
    from sglang.srt.environ import envs

    layer_id = layer_id_override if layer_id_override is not None else layer.layer_id
    k_buffer = pool.k_buffer[layer_id - pool.start_layer]
    v_buffer = pool.v_buffer[layer_id - pool.start_layer]
    enabled = bool(
        is_hcu()
        and envs.SGLANG_ENABLE_M3_STACK1_FP8_KV_STORE.get()
        and getattr(pool, "_hcu_m3_scaled_fp8_store", False)
        and not pool.is_quantized_kv_cache
        and cache_k.dtype != pool.dtype
        and pool.dtype == torch.float8_e4m3fn
        and pool.store_dtype in (pool.dtype, torch.uint8)
        and k_scale is not None
        and v_scale is not None
        and dcp_kv_mask is None
        and not pool.use_hnd
        and k_buffer.dim() == v_buffer.dim() == 3
    )
    if not enabled:
        return original(
            pool,
            layer,
            loc_info,
            cache_k,
            cache_v,
            k_scale,
            v_scale,
            layer_id_override,
            dcp_kv_mask,
        )

    from sglang.srt.mem_cache.memory_pool import unwrap_write_loc
    from sglang.srt.utils.async_probe import maybe_detect_oob

    pool._check_physical_write_loc(loc_info, "set_kv_buffer (MHA)")
    loc, _, _ = unwrap_write_loc(loc_info)
    maybe_detect_oob(loc, 0, pool.size + pool.page_size, "set_kv_buffer (MHA)")
    if k_buffer.dtype != pool.dtype:
        k_buffer = k_buffer.view(pool.dtype)
        v_buffer = v_buffer.view(pool.dtype)
    _scaled_fp8_set_kv_buffer(
        cache_k,
        cache_v,
        k_buffer,
        v_buffer,
        loc,
        k_scale,
        v_scale,
        pool.row_dim,
        pool.v_row_dim,
        pool.size + pool.page_size,
    )


def register_hooks() -> None:
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(
        "sglang.srt.mem_cache.memory_pool.MHATokenToKVPool.set_kv_buffer",
        around_set_kv_buffer,
        HookType.AROUND,
    )
