#include "cuda_kernels/gemm.cuh"

#include <cstddef>

#include <cuda_runtime.h>

#include "cuda_check.h"
#include "gemm_launch_config.h"

namespace cuda_kernels {
namespace {

constexpr int kTile = static_cast<int>(detail::kGemmTileSize);

__global__ void gemm_fp32_tiled_kernel(const float* __restrict__ a,
                                       const float* __restrict__ b, float* __restrict__ c,
                                       std::size_t m, std::size_t n, std::size_t k) {
  __shared__ float tile_a[kTile][kTile];
  __shared__ float tile_b[kTile][kTile];

  const std::size_t row = static_cast<std::size_t>(blockIdx.y) * kTile + threadIdx.y;
  const std::size_t col = static_cast<std::size_t>(blockIdx.x) * kTile + threadIdx.x;
  float acc = 0.0f;

  const std::size_t tiles = k / kTile + (k % kTile != 0);
  for (std::size_t tile = 0; tile < tiles; ++tile) {
    const std::size_t a_col = tile * kTile + threadIdx.x;
    const std::size_t b_row = tile * kTile + threadIdx.y;

    tile_a[threadIdx.y][threadIdx.x] = (row < m && a_col < k)
                                           ? a[row * k + a_col]
                                           : 0.0f;
    tile_b[threadIdx.y][threadIdx.x] = (b_row < k && col < n)
                                           ? b[b_row * n + col]
                                           : 0.0f;

    __syncthreads();
    for (int inner = 0; inner < kTile; ++inner) {
      acc = fmaf(tile_a[threadIdx.y][inner], tile_b[inner][threadIdx.x], acc);
    }
    __syncthreads();
  }

  if (row < m && col < n) {
    c[row * n + col] = acc;
  }
}

}  // namespace

void launch_gemm_fp32(const float* a, const float* b, float* c, std::size_t m,
                      std::size_t n, std::size_t k, void* stream) {
  if (m == 0 || n == 0 || k == 0) {
    return;
  }

  detail::GemmGrid geometry{};
  CUDA_CHECK(detail::make_gemm_grid(m, n, k, &geometry) ? cudaSuccess
                                                        : cudaErrorInvalidValue);

  const dim3 block(kTile, kTile);
  const dim3 grid(static_cast<unsigned int>(geometry.x),
                  static_cast<unsigned int>(geometry.y));
  gemm_fp32_tiled_kernel<<<grid, block, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      a, b, c, m, n, k);
  CUDA_CHECK_LAST_ERROR();
}

}  // namespace cuda_kernels
