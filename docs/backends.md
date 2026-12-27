# Native acceleration

Tensors live in MoonBit memory. All targets have a portable implementation.
The host CPU backend is resolved once during module initialization.
Set environment variables **before** launching the program.

| Target | Default execution | When unavailable |
| --- | --- | --- |
| macOS Native or LLVM | Apple Accelerate, including available vForce and LAPACK functions | MoonBit |
| Linux Native, glibc ≥ 2.34 | LP64 OpenBLAS from `libopenblas.so.0` | MoonBit |
| Other Native, JS, Wasm, Wasm GC | MoonBit | No shared library required |

Read `@tensail.blas_backend` to distinguish `Accelerate`, `OpenBLAS` and
`Portable`. It reports the CPU matrix multiplication provider. Individual
vector functions and factorizations fall back independently. For example,
the Linux path uses MoonBit Cholesky to avoid depending on a Fortran
character-argument ABI.

On Debian or Ubuntu the package `libopenblas0-pthread` provides a suitable
library. The loader checks the OpenBLAS configuration and skips builds
using 64-bit BLAS integers. Control its threads with
[`OPENBLAS_NUM_THREADS`](https://www.openmathlib.org/OpenBLAS/docs/runtime_variables/).
Tune for your batch size and concurrent environment count.

## Force a CPU path during testing

```sh
TENSAIL_BLAS=off TENSAIL_TEST_BACKEND=Portable moon test --target native --release
```

`TENSAIL_BLAS=off` disables dynamic math libraries and the Metal plugin.
The native runtime still supplies the numeric array allocator.
`TENSAIL_TEST_BACKEND` is read only in the native test suite. Use
`Accelerate` on macOS or `OpenBLAS` on a matching Linux installation to
make unexpected fallback fail the test.

## Optional Metal on macOS

The included Objective-C plugin uses Metal Performance Shaders for a
synchronous **Float32 matrix product**. Build it with the macOS SDK from
the repository root. The plugin is independent of the MoonBit build.

```sh
mkdir -p _build
xcrun clang -O3 -Wall -Wextra -Werror -dynamiclib -fobjc-arc \
  -framework Foundation -framework Metal -framework MetalPerformanceShaders \
  metal/sgemm.m -o _build/libtensail_metal.dylib
```

Enable it for one invocation with the absolute path of a trusted library.
The path authorizes loading native code into the current process.

```sh
TENSAIL_METAL="$PWD/_build/libtensail_metal.dylib" \
  moon bench --target native --release -p ZSeanYves/tensail -f accelerator_bench_test.mbt
```

A matrix product is eligible when **each** of M, N and K is at least
`TENSAIL_METAL_MIN_DIM` (default 3072). A batched product is considered
one matrix at a time. A product in backward can also qualify.
Small policy networks, Float64 computations and other operations remain on
the CPU. No GPU driver or plugin is needed to run any example.

- `@tensail.metal_stats()` returns `None` when the plugin is disabled or
  unavailable. This includes invalid paths, incompatible entry points and
  missing Metal devices.
- `Some(stats)` exposes `min_dim`, `completed` and `fallbacks`. Successful
  matrix commands increment `completed`. A failed attempt is recomputed
  by CPU BLAS and increments `fallbacks`. Ineligible operations increment
  neither counter. Read deltas around a workload.
- The plugin packs only the logical row width. This matters for an offset
  view of a wider allocation. Transfers, completion and copying the result
  back to host storage are included in the [benchmark](benchmarks.zh-CN.md).
  A host round trip can outweigh GPU computation.
- The plugin can reuse one idle Metal buffer per input and one for the
  result, only at the same byte size. Idle buffers are
  [purgeable](https://developer.apple.com/documentation/metal/reducing-the-memory-footprint-of-metal-apps)
  under memory pressure. A later call overwrites all logical elements.
  Input addresses and tensor values are never used as cache keys.

To verify actual device execution on a compatible Mac, lower the threshold
for the test process. The native test checks six products from a batched
forward and both gradients, and requires zero fallback.

```sh
TENSAIL_METAL="$PWD/_build/libtensail_metal.dylib" \
  TENSAIL_METAL_MIN_DIM=1 TENSAIL_TEST_BACKEND=Metal \
  moon test --target native --release --deny-warn
```

The forced threshold is for coverage. Leave it unset for normal use.
For repeated deployments, benchmark the actual matrix shapes and compare
both dispatch counts and end-to-end wall time.
