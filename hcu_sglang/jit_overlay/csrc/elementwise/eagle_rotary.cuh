// Adapted from
// https://github.com/vllm-project/vllm/blob/014ece97c7aa49084a1119dca792af081a18dbc1/csrc/pos_encoding_kernels.cu

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>
#include <sgl_kernel/utils.cuh>
#include <tvm/ffi/container/tensor.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace sglang {

template <typename scalar_t, bool IS_NEOX>
inline __device__ void apply_eagle_token_rotary(
    scalar_t* __restrict__ arr,
    const scalar_t* __restrict__ cos_ptr,
    const scalar_t* __restrict__ sin_ptr,
    int rot_offset,
    int embed_dim) {
  int x_index, y_index;
  scalar_t cos, sin;
  if (IS_NEOX) {
    x_index = rot_offset;
    y_index = embed_dim + rot_offset;
    cos = SGLANG_LDG(cos_ptr + x_index);
    sin = SGLANG_LDG(sin_ptr + x_index);
  } else {
    x_index = 2 * rot_offset;
    y_index = 2 * rot_offset + 1;
    cos = SGLANG_LDG(cos_ptr + x_index / 2);
    sin = SGLANG_LDG(sin_ptr + x_index / 2);
  }
  const scalar_t x = arr[x_index];
  const scalar_t y = arr[y_index];
  arr[x_index] = x * cos - y * sin;
  arr[y_index] = y * cos + x * sin;
}

template <typename scalar_t, bool IS_NEOX>
inline __device__ void apply_eagle_rotary(
    scalar_t* __restrict__ query,
    scalar_t* __restrict__ key,
    const scalar_t* cache_ptr,
    int head_size,
    int num_heads,
    int num_kv_heads,
    int rot_dim,
    int token_idx,
    int64_t query_stride,
    int64_t key_stride,
    int64_t head_stride) {
  const int embed_dim = rot_dim / 2;
  const scalar_t* cos_ptr = cache_ptr;
  const scalar_t* sin_ptr = cache_ptr + embed_dim;
  const int nq = num_heads * embed_dim;
  for (int i = threadIdx.x; i < nq; i += blockDim.x) {
    const int head_idx = i / embed_dim;
    const int64_t token_head = token_idx * query_stride + head_idx * head_stride;
    apply_eagle_token_rotary<scalar_t, IS_NEOX>(
        query + token_head, cos_ptr, sin_ptr, i % embed_dim, embed_dim);
  }
  if (key != nullptr) {
    const int nk = num_kv_heads * embed_dim;
    for (int i = threadIdx.x; i < nk; i += blockDim.x) {
      const int head_idx = i / embed_dim;
      const int64_t token_head = token_idx * key_stride + head_idx * head_stride;
      apply_eagle_token_rotary<scalar_t, IS_NEOX>(
          key + token_head, cos_ptr, sin_ptr, i % embed_dim, embed_dim);
    }
  }
}

template <typename scalar_t, bool IS_NEOX>
__global__ void rotary_embedding_kernel(
    const int64_t* __restrict__ positions,
    scalar_t* __restrict__ query,
    scalar_t* __restrict__ key,
    const scalar_t* __restrict__ cos_sin_cache,
    int rot_dim,
    int64_t query_stride,
    int64_t key_stride,
    int64_t head_stride,
    int num_heads,
    int num_kv_heads,
    int head_size) {
  const int token_idx = blockIdx.x;
  const int64_t pos = positions[token_idx];
  const scalar_t* cache_ptr = cos_sin_cache + pos * rot_dim;
  apply_eagle_rotary<scalar_t, IS_NEOX>(
      query,
      key,
      cache_ptr,
      head_size,
      num_heads,
      num_kv_heads,
      rot_dim,
      token_idx,
      query_stride,
      key_stride,
      head_stride);
}

struct EagleRotaryEmbeddingKernel {
  static void run(
      tvm::ffi::TensorView positions,
      tvm::ffi::TensorView query,
      tvm::ffi::Optional<tvm::ffi::TensorView> key,
      int64_t head_size,
      tvm::ffi::TensorView cos_sin_cache,
      bool is_neox) {
    using namespace host;
    const int64_t num_tokens = positions.numel();
    const int32_t positions_ndim = positions.ndim();
    RuntimeCheck(positions_ndim == 1 || positions_ndim == 2);
    const int query_hidden_size = query.numel() / num_tokens;
    const int key_hidden_size = key.has_value() ? key.value().numel() / num_tokens : 0;
    RuntimeCheck(query_hidden_size % head_size == 0);
    RuntimeCheck(key_hidden_size % head_size == 0);
    const int num_heads = query_hidden_size / head_size;
    const int num_kv_heads = key.has_value() ? key_hidden_size / head_size : num_heads;
    RuntimeCheck(num_heads % num_kv_heads == 0);
    RuntimeCheck(query.dtype().code == kDLBfloat && query.dtype().bits == 16);
    RuntimeCheck(cos_sin_cache.dtype().code == kDLBfloat && cos_sin_cache.dtype().bits == 16);
    const int rot_dim = cos_sin_cache.size(1);
    const int seq_dim_idx = positions_ndim - 1;
    const int64_t query_stride = query.stride(seq_dim_idx);
    const int64_t key_stride = key.has_value() ? key.value().stride(seq_dim_idx) : 0;
    const int64_t head_stride = query.ndim() == positions_ndim + 2 ? query.stride(-2) : head_size;
    dim3 grid(num_tokens);
    dim3 block(std::min<int64_t>(num_heads * rot_dim / 2, 256));
    const cudaStream_t stream = LaunchKernel::resolve_device(query.device());
    if (is_neox) {
      rotary_embedding_kernel<__nv_bfloat16, true><<<grid, block, 0, stream>>>(
          static_cast<const int64_t*>(positions.data_ptr()),
          static_cast<__nv_bfloat16*>(query.data_ptr()),
          key.has_value() ? static_cast<__nv_bfloat16*>(key.value().data_ptr()) : nullptr,
          static_cast<const __nv_bfloat16*>(cos_sin_cache.data_ptr()),
          rot_dim,
          query_stride,
          key_stride,
          head_stride,
          num_heads,
          num_kv_heads,
          head_size);
    } else {
      rotary_embedding_kernel<__nv_bfloat16, false><<<grid, block, 0, stream>>>(
          static_cast<const int64_t*>(positions.data_ptr()),
          static_cast<__nv_bfloat16*>(query.data_ptr()),
          key.has_value() ? static_cast<__nv_bfloat16*>(key.value().data_ptr()) : nullptr,
          static_cast<const __nv_bfloat16*>(cos_sin_cache.data_ptr()),
          rot_dim,
          query_stride,
          key_stride,
          head_stride,
          num_heads,
          num_kv_heads,
          head_size);
    }
  }
};

}  // namespace sglang
