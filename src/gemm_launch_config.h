#pragma once

#include <cstddef>

namespace cuda_kernels {
namespace detail {

constexpr std::size_t kGemmTileSize = 16;
constexpr std::size_t kGemmMaxGridX = 2147483647ULL;
constexpr std::size_t kGemmMaxGridY = 65535ULL;

struct GemmGrid {
  std::size_t x;
  std::size_t y;
};

// Returns false when row-major element counts or CUDA grid dimensions cannot
// be represented safely. Zero dimensions are handled by the public launcher.
constexpr bool make_gemm_grid(std::size_t m, std::size_t n, std::size_t k,
                              GemmGrid* grid) noexcept {
  if (grid == nullptr || m == 0 || n == 0 || k == 0) {
    return false;
  }

  constexpr std::size_t kSizeMax = static_cast<std::size_t>(-1);
  if (m > kSizeMax / k || k > kSizeMax / n || m > kSizeMax / n) {
    return false;
  }
  constexpr std::size_t kMaxFloatElements = kSizeMax / sizeof(float);
  if (m * k > kMaxFloatElements || k * n > kMaxFloatElements ||
      m * n > kMaxFloatElements) {
    return false;
  }

  const std::size_t grid_x = n / kGemmTileSize + (n % kGemmTileSize != 0);
  const std::size_t grid_y = m / kGemmTileSize + (m % kGemmTileSize != 0);
  if (grid_x > kGemmMaxGridX || grid_y > kGemmMaxGridY) {
    return false;
  }

  grid->x = grid_x;
  grid->y = grid_y;
  return true;
}

}  // namespace detail
}  // namespace cuda_kernels
