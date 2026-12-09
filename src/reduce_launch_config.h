#pragma once

#include <cstddef>

#include "cuda_kernels/reduce.cuh"

#if defined(__CUDACC__)
#define CUDA_KERNELS_REDUCE_HOST_DEVICE __host__ __device__
#else
#define CUDA_KERNELS_REDUCE_HOST_DEVICE
#endif

namespace cuda_kernels {
namespace detail {

constexpr std::size_t kReduceBlockSize = 256;

struct ReduceLaunchGeometry {
  std::size_t blocks;
  std::size_t chunk;
};

CUDA_KERNELS_REDUCE_HOST_DEVICE constexpr std::size_t
reduce_ceil_div(std::size_t value, std::size_t divisor) noexcept {
  return value / divisor + (value % divisor != 0);
}

// Produces a non-zero, capped launch for every non-zero input. Division and
// remainder avoid the overflow in (value + divisor - 1) / divisor.
CUDA_KERNELS_REDUCE_HOST_DEVICE constexpr bool
make_reduce_launch_geometry(std::size_t n, ReduceLaunchGeometry* geometry) noexcept {
  if (geometry == nullptr) {
    return false;
  }
  if (n == 0) {
    geometry->blocks = 0;
    geometry->chunk = 0;
    return true;
  }

  const std::size_t requested_blocks = reduce_ceil_div(n, kReduceBlockSize);
  const std::size_t blocks =
      requested_blocks < kReduceMaxBlocks ? requested_blocks : kReduceMaxBlocks;
  const std::size_t chunk = reduce_ceil_div(n, blocks);

  // The largest block index is blocks - 1. Check its product once so every
  // block start computed by the kernel is representable.
  constexpr std::size_t kSizeMax = static_cast<std::size_t>(-1);
  if (blocks > 1 && chunk > kSizeMax / (blocks - 1)) {
    return false;
  }

  geometry->blocks = blocks;
  geometry->chunk = chunk;
  return true;
}

// Compute [start, end) without forming start + chunk until it is bounded by
// n - start. The same helper is used by host boundary tests and the CUDA kernel.
CUDA_KERNELS_REDUCE_HOST_DEVICE constexpr bool
make_reduce_chunk_bounds(std::size_t n, ReduceLaunchGeometry geometry,
                         std::size_t block_index, std::size_t* start,
                         std::size_t* end) noexcept {
  if (start == nullptr || end == nullptr || geometry.blocks == 0 || geometry.chunk == 0 ||
      block_index >= geometry.blocks) {
    return false;
  }

  constexpr std::size_t kSizeMax = static_cast<std::size_t>(-1);
  if (block_index > kSizeMax / geometry.chunk) {
    return false;
  }

  const std::size_t block_start = geometry.chunk * block_index;
  if (block_start >= n) {
    return false;
  }

  const std::size_t remaining = n - block_start;
  const std::size_t count = geometry.chunk < remaining ? geometry.chunk : remaining;
  *start = block_start;
  *end = block_start + count;
  return true;
}

}  // namespace detail
}  // namespace cuda_kernels

#undef CUDA_KERNELS_REDUCE_HOST_DEVICE
