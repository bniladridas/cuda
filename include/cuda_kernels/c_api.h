#ifndef CUDA_KERNELS_C_API_H
#define CUDA_KERNELS_C_API_H

#include <stdint.h>

#ifdef __cplusplus
#define CUDA_KERNELS_C_NOEXCEPT noexcept
extern "C" {
#else
#define CUDA_KERNELS_C_NOEXCEPT
#endif

#define CUDA_KERNELS_C_API_VERSION 1u

typedef int32_t cuda_kernels_status;

enum {
  CUDA_KERNELS_STATUS_SUCCESS = 0,
  CUDA_KERNELS_STATUS_INVALID_ARGUMENT = 1,
  CUDA_KERNELS_STATUS_SIZE_OVERFLOW = 2,
  CUDA_KERNELS_STATUS_INSUFFICIENT_SCRATCH = 3
};

uint32_t cuda_kernels_c_api_version(void) CUDA_KERNELS_C_NOEXCEPT;
const char *cuda_kernels_status_string(cuda_kernels_status status) CUDA_KERNELS_C_NOEXCEPT;

/* Device allocations and stream handles are caller-owned. No allocation,
 * deallocation, copy, or synchronization is performed by this API.
 * For n == 0, vecadd accepts null data pointers and enqueues no work.
 * For n > 0, all pointers must be non-null and the three ranges non-overlapping.
 */
cuda_kernels_status cuda_kernels_vecadd_f32(const float *device_a,
                                             const float *device_b,
                                             float *device_c, uint64_t n,
                                             void *stream) CUDA_KERNELS_C_NOEXCEPT;

/* Returns 0 for n == 0 and 4096 for positive n. UINT64_MAX means n cannot
 * be represented by size_t on this host.
 */
uint64_t cuda_kernels_reduce_scratch_elems(uint64_t n) CUDA_KERNELS_C_NOEXCEPT;

/* device_out is required even for n == 0. For n == 0, x and scratch may be
 * null. For n > 0, all pointers must be non-null, ranges must not overlap,
 * and scratch_elements must meet the helper's requirement.
 */
cuda_kernels_status cuda_kernels_reduce_f32(const float *device_x,
                                             float *device_out,
                                             float *device_scratch,
                                             uint64_t n,
                                             uint64_t scratch_elements,
                                             void *stream) CUDA_KERNELS_C_NOEXCEPT;
cuda_kernels_status cuda_kernels_reduce_f64(const double *device_x,
                                             double *device_out,
                                             double *device_scratch,
                                             uint64_t n,
                                             uint64_t scratch_elements,
                                             void *stream) CUDA_KERNELS_C_NOEXCEPT;

#ifdef __cplusplus
}
#endif

#undef CUDA_KERNELS_C_NOEXCEPT
#endif
