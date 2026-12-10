#include "cuda_kernels/c_api.h"

#include <cstddef>
#include <cstdint>
#include <limits>

#include "cuda_kernels/reduce.cuh"
#include "cuda_kernels/vecadd.cuh"

namespace {

template <typename T>
cuda_kernels_status validate_reduction(const T* x, T* out, T* scratch, uint64_t n,
                                       uint64_t scratch_elements) noexcept {
  if (out == nullptr) {
    return CUDA_KERNELS_STATUS_INVALID_ARGUMENT;
  }

  const uint64_t max_elements =
      static_cast<uint64_t>(std::numeric_limits<std::size_t>::max() / sizeof(T));
  if (n > max_elements) {
    return CUDA_KERNELS_STATUS_SIZE_OVERFLOW;
  }
  if (n == 0) {
    return CUDA_KERNELS_STATUS_SUCCESS;
  }
  if (x == nullptr || scratch == nullptr) {
    return CUDA_KERNELS_STATUS_INVALID_ARGUMENT;
  }

  const uint64_t required = static_cast<uint64_t>(
      cuda_kernels::launch_reduce_scratch_elems<T>(static_cast<std::size_t>(n)));
  if (scratch_elements < required) {
    return CUDA_KERNELS_STATUS_INSUFFICIENT_SCRATCH;
  }
  if (scratch_elements >
      static_cast<uint64_t>(std::numeric_limits<std::size_t>::max() / sizeof(T))) {
    return CUDA_KERNELS_STATUS_SIZE_OVERFLOW;
  }
  return CUDA_KERNELS_STATUS_SUCCESS;
}

}  // namespace

extern "C" uint32_t cuda_kernels_c_api_version(void) noexcept {
  return CUDA_KERNELS_C_API_VERSION;
}

extern "C" const char* cuda_kernels_status_string(cuda_kernels_status status) noexcept {
  switch (status) {
  case CUDA_KERNELS_STATUS_SUCCESS:
    return "success";
  case CUDA_KERNELS_STATUS_INVALID_ARGUMENT:
    return "invalid argument";
  case CUDA_KERNELS_STATUS_SIZE_OVERFLOW:
    return "size overflow";
  case CUDA_KERNELS_STATUS_INSUFFICIENT_SCRATCH:
    return "insufficient reduction scratch";
  default:
    return "unknown status";
  }
}

extern "C" cuda_kernels_status cuda_kernels_vecadd_f32(const float* device_a,
                                                       const float* device_b,
                                                       float* device_c, uint64_t n,
                                                       void* stream) noexcept {
  if (n >
      static_cast<uint64_t>(std::numeric_limits<std::size_t>::max() / sizeof(float))) {
    return CUDA_KERNELS_STATUS_SIZE_OVERFLOW;
  }
  if (n == 0) {
    return CUDA_KERNELS_STATUS_SUCCESS;
  }
  if (device_a == nullptr || device_b == nullptr || device_c == nullptr) {
    return CUDA_KERNELS_STATUS_INVALID_ARGUMENT;
  }
  cuda_kernels::launch_vecadd(device_a, device_b, device_c, static_cast<std::size_t>(n),
                              stream);
  return CUDA_KERNELS_STATUS_SUCCESS;
}

extern "C" uint64_t cuda_kernels_reduce_scratch_elems(uint64_t n) noexcept {
  if (n > static_cast<uint64_t>(std::numeric_limits<std::size_t>::max())) {
    return UINT64_MAX;
  }
  return n == 0 ? 0 : static_cast<uint64_t>(cuda_kernels::kReduceMaxBlocks);
}

extern "C" cuda_kernels_status
cuda_kernels_reduce_f32(const float* device_x, float* device_out, float* device_scratch,
                        uint64_t n, uint64_t scratch_elements, void* stream) noexcept {
  const cuda_kernels_status status =
      validate_reduction(device_x, device_out, device_scratch, n, scratch_elements);
  if (status != CUDA_KERNELS_STATUS_SUCCESS) return status;
  cuda_kernels::launch_reduce(device_x, device_out, device_scratch,
                              static_cast<std::size_t>(n), stream);
  return CUDA_KERNELS_STATUS_SUCCESS;
}

extern "C" cuda_kernels_status cuda_kernels_reduce_f64(const double* device_x,
                                                       double* device_out,
                                                       double* device_scratch, uint64_t n,
                                                       uint64_t scratch_elements,
                                                       void* stream) noexcept {
  const cuda_kernels_status status =
      validate_reduction(device_x, device_out, device_scratch, n, scratch_elements);
  if (status != CUDA_KERNELS_STATUS_SUCCESS) return status;
  cuda_kernels::launch_reduce(device_x, device_out, device_scratch,
                              static_cast<std::size_t>(n), stream);
  return CUDA_KERNELS_STATUS_SUCCESS;
}
