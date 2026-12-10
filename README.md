<p align="center">
  <img src="assets/banner.png" alt="A quiet blue computing grid with a single teal cube" width="100%">
</p>

<h1 align="center">CUDA</h1>

<p align="center">
  <strong>Hand-written kernels. Checked against the CPU. Measured, never guessed.</strong>
</p>

<p align="center">
  <a href="https://github.com/bniladridas/cuda/actions/workflows/ci.yml"><img src="https://github.com/bniladridas/cuda/actions/workflows/ci.yml/badge.svg" alt="CPU checks"></a>
  <img src="https://img.shields.io/badge/GPU%20validation-pending-orange" alt="GPU validation pending">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="MIT license"></a>
</p>

<p align="center">
  <a href="#get-started">Get started</a> ·
  <a href="#the-kernels">Kernels</a> ·
  <a href="#how-we-validate">Validation</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#roadmap">Roadmap</a>
</p>

<br>

## Built on three ideas

| **Correctness first** | **Reproducible** | **Measured** |
| :-- | :-- | :-- |
| Every kernel is verified against a CPU reference before anything else happens. | Results come with the hardware and software details needed to repeat them. | Optimization follows evidence. No number is published until a real device produces it. |

Every kernel here is written from scratch. Vendor libraries such as CUB may
appear as benchmark baselines, never as substitutes.

<br>

## An honest status

> **GPU runtime validation is pending.**
> Hosted CPU checks cover host-side code and reference maths. The CUDA compile
> job builds device code but never runs it. No kernel has executed on an NVIDIA
> device yet, so no performance numbers are published. A passing CPU build or a
> skipped GPU test is not evidence of GPU correctness.

<br>

## The kernels

Seven kernels, each with a CPU reference and a GPU test.

| Kernel | What it does | Tests | GPU run |
| :-- | :-- | :-: | :-: |
| `vecadd` | `c = a + b`, grid-stride | Written | Pending |
| `reduce` | Sum over `float` / `double`, warp-shuffle tree, two passes | Written | Pending |
| `softmax` | Stable row-wise FP32 normalization, one block per row | Written | Pending |
| `gemm` | Row-major FP32 matrix multiply, 16×16 shared-memory tiles | Written | Pending |
| `int8_gemm` | Signed int8 matrix multiply, int32 accumulation | Written | Pending |
| `layernorm` | Row-wise FP32 normalization, population variance | Written | Pending |
| `attention` | Staged, non-causal, single-head FP32 scaled dot-product attention | Written | Pending |

<details>
<summary><strong>How each kernel works</strong></summary>

<br>

**`reduce`**: Two passes, so any `n` uses at most 4096 blocks. Both passes
share one block reduction: a warp shuffle tree, the 8 warp totals in shared
memory, then a second shuffle tree.

```mermaid
flowchart TB
    subgraph P1["Pass 1: reduce_partial_kernel, one block per chunk"]
        direction TB
        A["Grid-stride load<br/>x[start + tid], stride 256"] --> B["Warp shuffle down<br/>offsets 16, 8, 4, 2, 1"]
        B --> C["Lane 0 of each warp writes<br/>warp_sums[warp] in shared memory"]
        C --> D["__syncthreads"]
        D --> E["Warp 0 reduces the 8 warp totals<br/>lanes past 8 contribute 0"]
        E --> F["Thread 0 writes partials[blockIdx.x]"]
    end
    P1 --> G["partials: at most 4096 values<br/>in caller-supplied scratch"]
    G --> P2["Pass 2: reduce_final_kernel, one block<br/>same shuffle tree, writes out[0]"]
```

The last block extends to `n`, so the remainder is never stranded. Results are
not bit-reproducible across launch configurations, because float addition is
not associative. Tests use a relative tolerance, not equality.

**`softmax`**: One block per row. Strided passes find the row maximum, sum the
max-subtracted exponentials, and write normalized values. Warp shuffles and
shared memory combine the eight warp partials. Any positive width works,
including non-powers of two. Empty dimensions are no-ops.

**`layernorm`**: One block per row. Computes the mean, then the population
variance in a second pass, then applies
`(x - mean) / sqrt(variance + epsilon) * gamma + beta`. Default epsilon is
`1e-5`; callers may pass another finite positive value. Invalid epsilon aborts
under the fail-fast error policy. Output must not overlap input, gamma, or beta.

**`gemm`**: One block computes a 16×16 output tile. Threads cooperatively load
A and B tiles into shared memory, accumulate with FP32 fused multiply-add, and
mask partial edge tiles. The launcher takes an explicit stream and treats zero
dimensions as no-ops.

**`int8_gemm`**: A portable scalar path: one output per thread, signed int8
products accumulated in int32. Reduction length is capped at 131071 so every
int8 pair stays within int32 range. For symmetric per-tensor quantization with
zero-points at zero, dequantize with the product of the two input scales. No
architecture-specific integer matrix instruction or inference-runtime
compatibility is claimed.

**`attention`**: Staged scaled dot-product attention: scores, normalized
probabilities, then output. Tests compare each stage against a double-precision
CPU reference.

</details>

<details>
<summary><strong>API contract</strong></summary>

<br>

Launchers are asynchronous and report immediate launch failures with a
fail-fast check. Synchronize the relevant stream before consuming results. See
[`docs/api.md`](docs/api.md) for error reporting and a usage example.

</details>

<br>

## Get started

```bash
./runners/build.sh      # configure and build
./runners/test.sh       # run every test
./runners/benchmark.sh  # time the kernels (needs an NVIDIA GPU)
```

`build.sh` works on any Linux or macOS machine. Without a CUDA toolkit it
builds the host-side tests only and tells you so. With `nvcc` it builds the
kernels too.

Building for one GPU is faster. The architecture list defaults to
`70;75;80;86;89;90` (Volta through Hopper):

```bash
CUDA_KERNELS_ARCH="86" ./runners/build.sh   # for example, an A10
```

### What you need

| | Host checks | Kernels and GPU tests |
| :-- | :-- | :-- |
| **OS** | Linux or macOS | Linux |
| **GPU** | None | NVIDIA, compute capability 7.0+ |
| **Toolkit** | None | Driver 525+, CUDA 12.x, `nvcc` on `PATH` |
| **Build** | CMake 3.24+, C++17 (GCC or Clang), Bash | Same |
| **Extras** | Python 3 for benchmark JSON; matplotlib for plots | Same |

Native Windows is not supported; the scripts are Bash. Host C++ builds with
`-Wall -Wextra -Wpedantic -Werror` (disable `-Werror` with
`-DCUDA_KERNELS_WERROR=OFF`). Self-hosted runner setup is in
[`docs/hardware.md`](docs/hardware.md).

<br>

## How we validate

Evidence is reported in three separate stages, and none stands in for another.

| Stage | Where it runs | What it proves |
| :-- | :-- | :-- |
| **CPU checks** | GitHub-hosted | Host code builds; reference maths is right |
| **CUDA compile** | GitHub-hosted, `nvcc` 12.6.3 | Device code compiles for sm 70–90. Nothing executes |
| **GPU runtime** | Self-hosted NVIDIA runner | Kernels are correct on hardware. **Not yet run** |

### Reading test results

`test_host` runs anywhere. The seven GPU tests (`test_vecadd`, `test_reduce`,
`test_softmax`, `test_gemm`, `test_int8_gemm`, `test_layernorm`,
`test_attention`) need a device.

- With no device, a GPU test prints `SKIPPED: no CUDA device` and exits 0.
- **A skip is not a pass.** The runner flags it as `*** SKIPPED (not a pass)`.
- Set `GPU_REQUIRED=1` to turn a skip into a failure. CI does this on the GPU runner.
- Other CUDA errors, such as an insufficient driver, print a diagnostic and fail.
- "No kernel image is available" means the build lacks your GPU's architecture. Rebuild with `CUDA_KERNELS_ARCH` set to match, using the same `BUILD_DIR`.

<details>
<summary><strong>What the tests cover</strong></summary>

<br>

- **reduce**: empty input, sub-warp sizes, block boundaries (255/256/257), grid-stride sizes, odd lengths, all-zero and all-one data, large magnitudes, `double` cancellation.
- **softmax**: empty dimensions, one-column rows, uniform rows, large positive and negative logits, mixed magnitudes, irregular widths, multiple rows, non-default stream.
- **layernorm**: constant rows, single-feature rows, large magnitudes, irregular widths, non-default stream.
- **gemm**: scalar, rectangular, partial 16×16 edge tiles, K-edge cases, non-default stream.
- **attention**: scaled scores, probabilities, and output against a double-precision reference, including unequal sequence lengths and challenging logits.

</details>

<br>

## Benchmarks

```bash
./runners/benchmark.sh
./build/benchmarks/cuda_benchmarks --help
bash ./runners/gemm-benchmark.sh
bash ./runners/layernorm-benchmark.sh
./build/benchmarks/cuda_attention_benchmarks
./build/benchmarks/cuda_int8_gemm_benchmarks
```

Correctness always runs before timing. If any kernel fails against its CPU
reference, the benchmark exits 1 and prints no timings.

```mermaid
flowchart LR
    A["Correctness gate<br/>every kernel, every size"] -->|"all pass"| B["Warmup<br/>20 launches, discarded"]
    A -->|"any failure"| X["Exit 1<br/>no timings"]
    B --> C["7 timed batches<br/>200 launches each"]
    C --> D["Per-launch time<br/>batch total / 200"]
    D --> E["Report median, min, p90"]
```

The **median** is the headline figure; min and p90 show spread. Timing runs
launch to completion, so it reflects what a caller actually pays.

The main, GEMM, and LayerNorm scripts publish JSON with provenance. The
attention and int8 GEMM binaries print to standard output. Methodology lives in
[`docs/methodology.md`](docs/methodology.md).

**No results are recorded yet.** To produce the first run on a free Kaggle GPU
session, follow [`docs/kaggle-run.md`](docs/kaggle-run.md).

<details>
<summary><strong>Plotting a result</strong></summary>

<br>

```bash
PEAK_GBPS=600 ./runners/plot.sh   # writes benchmarks/results/<result>.png
```

Uses the newest file in `benchmarks/results/` and needs matplotlib. With no
result file or no `PEAK_GBPS`, it exits 2 and draws nothing. It has only been
exercised against hand-made fixtures. There is deliberately no chart in this
README: the first one will ship alongside the JSON it was drawn from, so every
image traces back to a recorded run.

</details>

<br>

## Continuous integration

| Job | Runs on | Purpose |
| :-- | :-- | :-- |
| `cpu` | Hosted | yamllint, actionlint, host build and reference tests, formatting, clang-tidy, offline tests for the automation tools |
| `python` | Hosted | Ruff, coverage, and Python suites for the automation tools. Dependencies pinned in `requirements-dev.txt` |
| `cuda-compile` | Hosted, `nvidia/cuda:12.6.3-devel-ubuntu22.04` | Compiles kernels, tests, and benchmarks for sm 70–90. Compile evidence only |
| `gpu` | Self-hosted NVIDIA | Compiles, runs GPU tests with `GPU_REQUIRED=1`, runs a benchmark. Gated on `CUDA_CI_ENABLED=true`. **Has never run** |
| `codeql` | Hosted | Scheduled C/C++ and Actions analysis. Does not extract `.cu` files, so kernels are not scanned |

<details>
<summary><strong>Repository automation</strong></summary>

<br>

CUDA Actions is a set of repository-owned workflows for issue triage, pull
request evidence, review assistance, and guarded Git operations. They support
maintainer decisions. They do not replace code review, required checks, or
branch protection.

<p align="center">
  <img src="assets/cuda-actions.png" alt="Overview of CUDA Actions intelligence and automation workflows" width="640">
</p>

The design principle: **separate analysis from writes.** Read-only jobs inspect
trusted data and publish evidence. Anything that changes labels, branches,
files, or issues requires explicit authorization, fresh-state checks, and
protected environments where configured.

| System | Purpose | Safeguard |
| :-- | :-- | :-- |
| [Issue Intelligence](.github/workflows/issueintel.yml) | Assesses new issues against repository context | Rechecks the issue before publishing |
| [Labels](.github/workflows/labels.yml) · [PR metadata review](.github/workflows/labelreview.yml) | Proposes issue labels and PR labels or milestones | Writes need the approval gate |
| [CUDA Review](.github/workflows/review.yml) | Bounded, model-assisted review of the exact PR head | Read-only; verifies live head before publishing |
| [Confidence Evidence](.github/workflows/confidence.yml) | Summarizes evidence and blockers in the Checks UI | Read-only, advisory; not a correctness probability |
| [Scope Guard](.github/workflows/scopeguard.yml) | Compares PR title scope with changed files | Read-only; never blocks or merges |
| [Conflict Resolution](.github/workflows/conflict.yml) | Bounded AI-assisted conflict resolution | Checks authorization and exact PR state |
| [PR Repair](.github/workflows/repair.yml) | Prepares a proposed repair for review | Explicit dispatch, exact SHAs, protected write approval |
| [Issue Landing](.github/workflows/landing.yml) | Reports whether linked issues reached the default branch | Closing an issue is a separate approved step |
| [Rebase](.github/workflows/rebase.yml) · [Squash](.github/workflows/squash.yml) | Maintainer-authorized rebase and squash merge | Validates refs and checks; never bypasses branch protection |
| [Codex review](.github/workflows/codex.yml) | Requests an external Codex review | Explicit label; separate from CUDA Review |

Also included: PR creation and description refresh, title suggestions,
formatting reports and approved repair (`format-fix:approved`), `pr-lock` on
merged PRs, and repository stewardship reports. Setup and details:
[CUDA Review](docs/review.md) · [PR evidence](docs/confidence.md) ·
[Scope Guard](docs/scopeguard.md) · [PR metadata](docs/labelreview.md) ·
[Issue landing](docs/landing.md) · [Rebase](docs/rebase.md) ·
[Squash](docs/squash.md) · [PR creation](docs/creation.md).

</details>

<details>
<summary><strong>Repository layout</strong></summary>

<br>

```
include/cuda_kernels/   Public launcher APIs (no CUDA types in signatures)
src/                    Kernel implementations
kernels/                Library target
tests/                  Host reference checks and GPU correctness tests
benchmarks/             Timing harness and specialized benchmarks
runners/                Build, test, and benchmark scripts
docs/                   API, hardware, methodology, and workflow guides

confidence/             PR evidence engine
scopeguard/             PR title scope check
prtitle/                PR title suggestions
prcreate/               PR creation and body refresh
labels/                 Issue label review
format/                 Approval-gated formatting repair
landing/                Issue landing reports
squash/                 Squash-merge policy
rebase/                 Safe rebase and bounded repair
gpupolicy/              Authorization policy for GPU CI
issueintel/             Issue triage and classification
review/                 CUDA review publisher
steward/                Repository maintenance reports
```

</details>

<br>

## Roadmap

**Next: GPU validation and profiling.** Run all seven kernels on an NVIDIA
device, record correctness results and benchmark provenance, then profile the
tiled GEMM kernel. Use the profile to guide tile-size and occupancy work, with
vendor-library comparisons measured separately.

GPU-dependent optimization waits on a recorded NVIDIA device result.

CUDA C++ stays the implementation core. An optional C ABI and Fortran
`ISO_C_BINDING` example currently cover vecadd and reduction only. See
[`docs/c-api.md`](docs/c-api.md) and
[`docs/language-roadmap.md`](docs/language-roadmap.md).

<br>

## License

MIT. See [`LICENSE`](LICENSE).
