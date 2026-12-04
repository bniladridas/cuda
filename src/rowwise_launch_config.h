#pragma once

#include <cstddef>

namespace cuda_kernels {
namespace detail {

constexpr std::size_t kRowwiseMaxGridX = 2147483647ULL;

// Validate a row-per-block launch before narrowing rows to the CUDA grid type.
// The row-major FP32 allocation must fit both size_t element and byte counts.
// Zero dimensions are handled as no-ops by the public launchers.
constexpr bool make_rowwise_launch_grid(std::size_t rows, std::size_t columns,
                                        unsigned int* grid_x) noexcept {
  if (grid_x == nullptr || rows == 0 || columns == 0 ||
      rows > kRowwiseMaxGridX) {
    return false;
  }

  constexpr std::size_t kSizeMax = static_cast<std::size_t>(-1);
  if (rows > kSizeMax / columns) {
    return false;
  }

  const std::size_t elements = rows * columns;
  if (elements > kSizeMax / sizeof(float)) {
    return false;
  }

  *grid_x = static_cast<unsigned int>(rows);
  return true;
}

}  // namespace detail
}  // namespace cuda_kernels
