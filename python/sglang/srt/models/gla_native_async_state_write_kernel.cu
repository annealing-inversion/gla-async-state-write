#include <torch/extension.h>

#include <ATen/Dispatch.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

template <typename scalar_t>
__device__ __forceinline__ float to_float_device(scalar_t x) {
  return static_cast<float>(x);
}

template <>
__device__ __forceinline__ float to_float_device<c10::BFloat16>(c10::BFloat16 x) {
  return static_cast<float>(x);
}

template <typename scalar_t>
__device__ __forceinline__ scalar_t from_float_device(float x) {
  return static_cast<scalar_t>(x);
}

template <>
__device__ __forceinline__ c10::BFloat16 from_float_device<c10::BFloat16>(float x) {
  return c10::BFloat16(x);
}

__device__ __forceinline__ float warp_reduce_sum(float value) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    value += __shfl_down_sync(0xffffffff, value, offset);
  }
  return value;
}

template <typename scalar_t>
__global__ void gla_output_only_kernel(
    const float* __restrict__ state,
    const scalar_t* __restrict__ q,
    const scalar_t* __restrict__ k,
    const scalar_t* __restrict__ v,
    const scalar_t* __restrict__ gk,
    scalar_t* __restrict__ out,
    int64_t total,
    int H,
    int V,
    int K,
    float scale) {
  const int lane = threadIdx.x & 31;
  const int warp_id = threadIdx.x >> 5;
  const int warps_per_block = blockDim.x >> 5;
  int64_t idx = (int64_t)blockIdx.x * warps_per_block + warp_id;
  if (idx >= total) {
    return;
  }
  int v_idx = idx % V;
  int h = (idx / V) % H;
  int b = idx / (V * H);

  int64_t q_base = ((int64_t)b * H + h) * K;
  int64_t v_base = ((int64_t)b * H + h) * V;
  int64_t state_base = (((int64_t)b * H + h) * V + v_idx) * K;

  float hist = 0.0f;
  float qk = 0.0f;
  for (int kk = lane; kk < K; kk += 32) {
    float qv = to_float_device(q[q_base + kk]) * scale;
    float kv = to_float_device(k[q_base + kk]);
    float decay = __expf(to_float_device(gk[q_base + kk]));
    hist += qv * decay * state[state_base + kk];
    qk += qv * kv;
  }

  hist = warp_reduce_sum(hist);
  qk = warp_reduce_sum(qk);

  if (lane == 0) {
    float cur = qk * to_float_device(v[v_base + v_idx]);
    out[((int64_t)b * H + h) * V + v_idx] = from_float_device<scalar_t>(hist + cur);
  }
}

template <typename scalar_t>
__global__ void gla_state_update_kernel(
    const float* __restrict__ state,
    const scalar_t* __restrict__ k,
    const scalar_t* __restrict__ v,
    const scalar_t* __restrict__ gk,
    float* __restrict__ next_state,
    int64_t total,
    int H,
    int V,
    int K) {
  int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }
  int kk = idx % K;
  int v_idx = (idx / K) % V;
  int h = (idx / (K * V)) % H;
  int b = idx / (K * V * H);

  int64_t q_base = ((int64_t)b * H + h) * K;
  int64_t v_base = ((int64_t)b * H + h) * V;
  float decay = __expf(to_float_device(gk[q_base + kk]));
  float cur = to_float_device(k[q_base + kk]) * to_float_device(v[v_base + v_idx]);
  next_state[idx] = state[idx] * decay + cur;
}

void launch_gla_output_only_kernel(
    const at::Tensor& state,
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    const at::Tensor& gk,
    at::Tensor& out,
    double scale,
    cudaStream_t stream) {
  const int B = q.size(0);
  const int H = q.size(2);
  const int K = q.size(3);
  const int V = v.size(3);
  const int64_t total = (int64_t)B * H * V;
  const int block = 256;
  const int warps_per_block = block / 32;
  const int grid = (total + warps_per_block - 1) / warps_per_block;
  AT_DISPATCH_FLOATING_TYPES_AND(at::ScalarType::BFloat16, q.scalar_type(),
                                 "gla_output_only_kernel", [&] {
    gla_output_only_kernel<scalar_t><<<grid, block, 0, stream>>>(
        state.data_ptr<float>(),
        q.data_ptr<scalar_t>(),
        k.data_ptr<scalar_t>(),
        v.data_ptr<scalar_t>(),
        gk.data_ptr<scalar_t>(),
        out.data_ptr<scalar_t>(),
        total,
        H,
        V,
        K,
        static_cast<float>(scale));
  });
}

void launch_gla_state_update_kernel(
    const at::Tensor& state,
    const at::Tensor& k,
    const at::Tensor& v,
    const at::Tensor& gk,
    at::Tensor& next_state,
    cudaStream_t stream) {
  const int B = k.size(0);
  const int H = k.size(2);
  const int K = k.size(3);
  const int V = v.size(3);
  const int64_t total = (int64_t)B * H * V * K;
  const int block = 256;
  const int grid = (total + block - 1) / block;
  AT_DISPATCH_FLOATING_TYPES_AND(at::ScalarType::BFloat16, k.scalar_type(),
                                 "gla_state_update_kernel", [&] {
    gla_state_update_kernel<scalar_t><<<grid, block, 0, stream>>>(
        state.data_ptr<float>(),
        k.data_ptr<scalar_t>(),
        v.data_ptr<scalar_t>(),
        gk.data_ptr<scalar_t>(),
        next_state.data_ptr<float>(),
        total,
        H,
        V,
        K);
  });
}
