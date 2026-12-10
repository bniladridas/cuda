#include <stddef.h>
#include <stdint.h>

#include "cuda_kernels/c_api.h"

uint32_t cuda_kernels_c_api_version(void) {
  return CUDA_KERNELS_C_API_VERSION;
}

const char* cuda_kernels_status_string(cuda_kernels_status status) {
  (void)status;
  return "test stub";
}

uint64_t cuda_kernels_reduce_scratch_elems(uint64_t n) {
  return n == 0 ? 0 : 4096;
}

cuda_kernels_status cuda_kernels_vecadd_f32(const float* a, const float* b, float* c,
                                            uint64_t n, void* stream) {
  (void)stream;
  if (n == 0) return CUDA_KERNELS_STATUS_SUCCESS;
  return a == NULL || b == NULL || c == NULL ? CUDA_KERNELS_STATUS_INVALID_ARGUMENT
                                             : CUDA_KERNELS_STATUS_SUCCESS;
}

cuda_kernels_status cuda_kernels_reduce_f32(const float* x, float* out, float* scratch,
                                            uint64_t n, uint64_t scratch_elements,
                                            void* stream) {
  (void)stream;
  if (out == NULL) return CUDA_KERNELS_STATUS_INVALID_ARGUMENT;
  if (n == 0) return CUDA_KERNELS_STATUS_SUCCESS;
  if (x == NULL || scratch == NULL) return CUDA_KERNELS_STATUS_INVALID_ARGUMENT;
  if (scratch_elements < 4096) return CUDA_KERNELS_STATUS_INSUFFICIENT_SCRATCH;
  return CUDA_KERNELS_STATUS_SUCCESS;
}

cuda_kernels_status cuda_kernels_reduce_f64(const double* x, double* out, double* scratch,
                                            uint64_t n, uint64_t scratch_elements,
                                            void* stream) {
  (void)stream;
  if (out == NULL) return CUDA_KERNELS_STATUS_INVALID_ARGUMENT;
  if (n == 0) return CUDA_KERNELS_STATUS_SUCCESS;
  if (x == NULL || scratch == NULL) return CUDA_KERNELS_STATUS_INVALID_ARGUMENT;
  if (scratch_elements < 4096) return CUDA_KERNELS_STATUS_INSUFFICIENT_SCRATCH;
  return CUDA_KERNELS_STATUS_SUCCESS;
}
