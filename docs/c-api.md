# C and Fortran interoperability

The optional C ABI currently exposes vector addition and reduction only. The
CUDA C++ kernels remain the implementation. The ABI is part of
`cuda_kernels::cudakernels` when CUDA is available. CPU-only smoke tests link
the same adapter against host-only launcher stubs, validating the language
boundary without claiming kernel execution.

## ABI and versioning

Include `cuda_kernels/c_api.h`. The ABI version is
`CUDA_KERNELS_C_API_VERSION`; increment it for incompatible changes.
Functions use fixed-width integer types, plain pointers, and an opaque
`void *` stream handle. No C++ namespace, template, overload, class,
reference, or exception crosses the ABI.

## Ownership and ordering

Device buffers and streams are caller-owned. The API does not allocate, free,
copy, or synchronize memory. Keep input, output, and scratch allocations alive
until the supplied stream completes. Synchronize the stream and check the CUDA
runtime result before consuming output.

For vector addition, positive-length ranges must be valid device allocations
and pairwise non-overlapping. A zero length is a no-op and accepts null data
pointers.

For reduction, output must contain one element. Positive-length calls require
an input of `n` elements and scratch of at least
`cuda_kernels_reduce_scratch_elems(n)` elements. The current implementation
requires 4096 scratch elements for positive lengths and zero for an empty
input. Input, output, and scratch ranges must not overlap. For an empty input,
output is still required, while input and scratch may be null; the result is
written asynchronously as zero.

## Status and CUDA errors

The ABI returns stable status values for invalid arguments, unrepresentable
byte counts, and insufficient scratch. The scratch helper returns
`UINT64_MAX` if `n` cannot be represented by `size_t`. Since Fortran has no
standard unsigned integer kind, the Fortran wrapper rejects negative counts
and scratch sizes before calling the C ABI. Its scratch helper maps the
`UINT64_MAX` sentinel to `-1_c_int64_t`.

The existing C++ launchers use the repository's fail-fast policy for immediate
CUDA API and launch errors. The adapter preserves that behavior: those errors
print a diagnostic and abort rather than returning a C status. Asynchronous
execution errors may surface during stream synchronization. A success status
means validation passed and work was enqueued, not that execution completed.

## Fortran

`examples/fortran/c_api.f90` uses `ISO_C_BINDING`, `type(c_ptr), value`
for caller-owned device pointers and stream handles, and
`integer(c_int64_t)` for element counts. It is ordinary Fortran
interoperability, not CUDA Fortran. It does not allocate device memory or
claim GPU execution.

## Host-only smoke tests

The C smoke test links the C++ adapter against test-only C++ launcher stubs.
The Fortran smoke test links the ISO_C_BINDING module against test-only C ABI
stubs. Together they verify C compilation, Fortran binding compilation,
linking, versioning, scratch sizing, and invalid-argument paths. They do not validate
CUDA launch behavior or kernel correctness. Fortran is optional at configure
time; when a Fortran compiler is present, CMake builds and runs its smoke test.
GPU runtime validation remains pending an NVIDIA runner.
