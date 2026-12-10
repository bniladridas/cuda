#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "cuda_kernels/c_api.h"

static void check(int condition, const char* message) {
  if (!condition) {
    fprintf(stderr, "FAIL [c_api]: %s\n", message);
    exit(1);
  }
}

int main(void) {
  float input[4] = {1.0f, 2.0f, 3.0f, 4.0f};
  float scratch[4096] = {0.0f};
  float output = 0.0f;
  double d_input[4] = {1.0, 2.0, 3.0, 4.0};
  double d_scratch[4096] = {0.0};
  double d_output = 0.0;

  check(cuda_kernels_c_api_version() == CUDA_KERNELS_C_API_VERSION, "ABI version");
  check(cuda_kernels_reduce_scratch_elems(0) == 0, "empty scratch size");
  check(cuda_kernels_reduce_scratch_elems(1) == 4096, "positive scratch size");
  check(cuda_kernels_status_string(CUDA_KERNELS_STATUS_INVALID_ARGUMENT) != NULL,
        "status string");

  check(cuda_kernels_vecadd_f32(NULL, NULL, NULL, 0, NULL) == CUDA_KERNELS_STATUS_SUCCESS,
        "empty vecadd accepts null pointers");
  check(cuda_kernels_vecadd_f32(NULL, input, &output, 1, NULL) ==
            CUDA_KERNELS_STATUS_INVALID_ARGUMENT,
        "vecadd rejects null input");
  check(cuda_kernels_vecadd_f32(input, input, &output, 4, NULL) ==
            CUDA_KERNELS_STATUS_SUCCESS,
        "valid vecadd forwards to C++ launcher");
  check(cuda_kernels_vecadd_f32(input, input, &output, UINT64_MAX, NULL) ==
            CUDA_KERNELS_STATUS_SIZE_OVERFLOW,
        "vecadd rejects byte overflow");

  check(cuda_kernels_reduce_f32(NULL, NULL, NULL, 0, 0, NULL) ==
            CUDA_KERNELS_STATUS_INVALID_ARGUMENT,
        "reduction requires output");
  check(cuda_kernels_reduce_f32(NULL, &output, NULL, 0, 0, NULL) ==
            CUDA_KERNELS_STATUS_SUCCESS,
        "empty reduction permits null input and scratch");
  check(cuda_kernels_reduce_f32(input, &output, scratch, 4, 1, NULL) ==
            CUDA_KERNELS_STATUS_INSUFFICIENT_SCRATCH,
        "reduction checks scratch length");
  check(cuda_kernels_reduce_f32(NULL, &output, scratch, 4, 4096, NULL) ==
            CUDA_KERNELS_STATUS_INVALID_ARGUMENT,
        "reduction rejects null input");
  check(cuda_kernels_reduce_f32(input, &output, scratch, 4, 4096, NULL) ==
            CUDA_KERNELS_STATUS_SUCCESS,
        "valid float32 reduction forwards");
  check(cuda_kernels_reduce_f64(d_input, &d_output, d_scratch, 4, 4096, NULL) ==
            CUDA_KERNELS_STATUS_SUCCESS,
        "valid float64 reduction forwards");

  puts("OK [c_api] C compile/link and argument validation passed");
  return 0;
}
