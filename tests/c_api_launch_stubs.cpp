#include <cstddef>
#include "cuda_kernels/reduce.cuh"
#include "cuda_kernels/vecadd.cuh"

namespace cuda_kernels {
void launch_vecadd(const float *, const float *, float *, std::size_t, void *) {}
void launch_reduce(const float *, float *, float *, std::size_t, void *) {}
void launch_reduce(const double *, double *, double *, std::size_t, void *) {}
}  // namespace cuda_kernels
