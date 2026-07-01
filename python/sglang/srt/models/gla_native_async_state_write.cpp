#include <torch/extension.h>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>

#include <mutex>
#include <memory>
#include <stdexcept>
#include <unordered_map>
#include <vector>

void launch_gla_output_only_kernel(
    const at::Tensor& state,
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    const at::Tensor& gk,
    at::Tensor& out,
    double scale,
    cudaStream_t stream);

void launch_gla_state_update_kernel(
    const at::Tensor& state,
    const at::Tensor& k,
    const at::Tensor& v,
    const at::Tensor& gk,
    at::Tensor& next_state,
    cudaStream_t stream);

namespace {

struct DeviceState {
  c10::cuda::CUDAStream side_stream;
  explicit DeviceState(int device_index)
      : side_stream(at::cuda::getStreamFromPool(false, device_index)) {}
};

std::mutex g_mutex;
std::unordered_map<int, std::unique_ptr<DeviceState>> g_device_states;
std::unordered_map<void*, cudaEvent_t> g_pending_state_events;

DeviceState& get_device_state(int device_index) {
  std::lock_guard<std::mutex> lock(g_mutex);
  auto it = g_device_states.find(device_index);
  if (it == g_device_states.end()) {
    it = g_device_states
             .emplace(device_index, std::make_unique<DeviceState>(device_index))
             .first;
  }
  return *it->second;
}

void check_cuda(cudaError_t err, const char* msg) {
  if (err != cudaSuccess) {
    throw std::runtime_error(std::string(msg) + ": " + cudaGetErrorString(err));
  }
}

void validate_inputs(
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    const at::Tensor& gk,
    const at::Tensor& initial_state) {
  TORCH_CHECK(q.is_cuda() && k.is_cuda() && v.is_cuda() && gk.is_cuda() &&
              initial_state.is_cuda(), "GLA async native op requires CUDA tensors");
  TORCH_CHECK(q.dim() == 4 && k.dim() == 4 && v.dim() == 4 && gk.dim() == 4,
              "q/k/v/gk must be rank-4 tensors");
  TORCH_CHECK(q.size(1) == 1 && k.size(1) == 1 && v.size(1) == 1 && gk.size(1) == 1,
              "GLA async native op only supports one-token decode");
  TORCH_CHECK(initial_state.dim() == 4, "initial_state must be rank-4 [B,H,V,K]");
  TORCH_CHECK(initial_state.scalar_type() == at::kFloat,
              "initial_state must be float32");
  TORCH_CHECK(q.scalar_type() == k.scalar_type() && q.scalar_type() == v.scalar_type() &&
              q.scalar_type() == gk.scalar_type(),
              "q/k/v/gk must have the same dtype");
  TORCH_CHECK(q.is_contiguous() && k.is_contiguous() && v.is_contiguous() &&
              gk.is_contiguous() && initial_state.is_contiguous(),
              "GLA async native op expects contiguous tensors");
  TORCH_CHECK(q.size(0) == k.size(0) && q.size(0) == v.size(0) &&
              q.size(0) == gk.size(0) && q.size(0) == initial_state.size(0),
              "batch size mismatch");
  TORCH_CHECK(q.size(2) == k.size(2) && q.size(2) == v.size(2) &&
              q.size(2) == gk.size(2) && q.size(2) == initial_state.size(1),
              "head count mismatch");
  TORCH_CHECK(q.size(3) == k.size(3) && q.size(3) == gk.size(3) &&
              q.size(3) == initial_state.size(3),
              "key dimension mismatch");
  TORCH_CHECK(v.size(3) == initial_state.size(2), "value dimension mismatch");
}

void wait_pending_state_if_needed(const at::Tensor& initial_state, cudaStream_t stream) {
  void* key = initial_state.data_ptr();
  cudaEvent_t event = nullptr;
  {
    std::lock_guard<std::mutex> lock(g_mutex);
    auto it = g_pending_state_events.find(key);
    if (it != g_pending_state_events.end()) {
      event = it->second;
      g_pending_state_events.erase(it);
    }
  }
  if (event != nullptr) {
    check_cuda(cudaStreamWaitEvent(stream, event, 0), "cudaStreamWaitEvent(state_done)");
    check_cuda(cudaEventDestroy(event), "cudaEventDestroy(state_done)");
  }
}

void record_tensor_on_stream(const at::Tensor& tensor, c10::cuda::CUDAStream stream) {
  c10::cuda::CUDACachingAllocator::recordStream(tensor.storage().data_ptr(), stream);
}

}  // namespace

std::vector<at::Tensor> async_state_write_decode(
    at::Tensor q,
    at::Tensor k,
    at::Tensor v,
    at::Tensor gk,
    at::Tensor initial_state,
    double scale) {
  q = q.contiguous();
  k = k.contiguous();
  v = v.contiguous();
  gk = gk.contiguous();
  initial_state = initial_state.contiguous();
  validate_inputs(q, k, v, gk, initial_state);

  const auto device_index = q.get_device();
  auto main_stream = at::cuda::getCurrentCUDAStream(device_index);
  auto& device_state = get_device_state(device_index);
  auto side_stream = device_state.side_stream;

  wait_pending_state_if_needed(initial_state, main_stream.stream());

  const int64_t B = q.size(0);
  const int64_t H = q.size(2);
  const int64_t V = v.size(3);
  const int64_t K = q.size(3);
  auto output = at::empty({B, 1, H, V}, q.options());
  auto next_state = at::empty({B, H, V, K}, initial_state.options());

  cudaEvent_t qkv_ready;
  cudaEvent_t state_done;
  check_cuda(cudaEventCreateWithFlags(&qkv_ready, cudaEventDisableTiming),
             "cudaEventCreate(qkv_ready)");
  check_cuda(cudaEventCreateWithFlags(&state_done, cudaEventDisableTiming),
             "cudaEventCreate(state_done)");
  check_cuda(cudaEventRecord(qkv_ready, main_stream.stream()), "cudaEventRecord(qkv_ready)");

  check_cuda(cudaStreamWaitEvent(side_stream.stream(), qkv_ready, 0),
             "cudaStreamWaitEvent(qkv_ready)");
  launch_gla_state_update_kernel(initial_state, k, v, gk, next_state, side_stream.stream());
  check_cuda(cudaEventRecord(state_done, side_stream.stream()), "cudaEventRecord(state_done)");
  check_cuda(cudaEventDestroy(qkv_ready), "cudaEventDestroy(qkv_ready)");

  launch_gla_output_only_kernel(initial_state, q, k, v, gk, output, scale, main_stream.stream());

  record_tensor_on_stream(initial_state, side_stream);
  record_tensor_on_stream(k, side_stream);
  record_tensor_on_stream(v, side_stream);
  record_tensor_on_stream(gk, side_stream);
  record_tensor_on_stream(next_state, side_stream);

  {
    std::lock_guard<std::mutex> lock(g_mutex);
    g_pending_state_events[next_state.data_ptr()] = state_done;
  }
  return {output, next_state};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("async_state_write_decode", &async_state_write_decode,
        "GLA decode output-only plus native async state write");
}
