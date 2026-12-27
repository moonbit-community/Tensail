# Native acceleration

A `Tensor` lives in MoonBit memory. An explicit `MetalTensor` owns a device
buffer. All targets support host execution of tensors and fixed-shape plans.
The host CPU backend is resolved once during module initialization.
Set environment variables **before** launching the program.

| Target | Default execution | When unavailable |
| --- | --- | --- |
| macOS Native or LLVM | Apple Accelerate, including available vForce and LAPACK functions | MoonBit |
| Linux Native, glibc ≥ 2.34 | LP64 OpenBLAS from `libopenblas.so.0` | MoonBit |
| Other Native, JS, Wasm, Wasm GC | MoonBit | No shared library required |

Read `@tensail.blas_backend` to distinguish `Accelerate`, `OpenBLAS` and
`Portable`. It reports the CPU matrix multiplication provider. Individual
vector routines and factorizations fall back independently. For example,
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

The plugin offers two Float32 paths. Eager matrix products can offload
synchronously. A compiled plan can keep data on the GPU and execute several
operations per submission. Build all Objective-C sources from the repository
root using the macOS SDK. The plugin is separate from the MoonBit build.
It compiles graph shaders at runtime through Metal.

```sh
mkdir -p _build
xcrun clang -O3 -Wall -Wextra -Werror -dynamiclib -fobjc-arc \
  -framework Foundation -framework Metal -framework MetalPerformanceShaders \
  metal/*.m -o _build/libtensail_metal.dylib
```

Enable it for one invocation with the absolute path of a trusted library.
The path authorizes loading native code into the current process.

```sh
TENSAIL_METAL="$PWD/_build/libtensail_metal.dylib" \
  moon bench --target native --release -p ZSeanYves/tensail -f accelerator_bench_test.mbt
```

### Eager GEMM

For ordinary tensors a matrix product is eligible when **each** of M, N and K is at least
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
- The GPU buffer pool is shared with compiled plans. No input address or
  tensor value is a cache key.

### Compiled plans and resident data

Build a fixed-shape graph with `Graph()`, declare its inputs in call order
and obtain a `Plan` with `compile`. Run it on host tensors with `plan.run`,
or compile device pipelines once with `plan.metal()`. The threshold above
does not apply to explicit plans. See the [executable examples](../src/README.mbt.md#fixed-shape-programs)
and the [design and source study](gpu.zh-CN.md).

1. Check `@tensail.metal_metrics()`. It returns `None` on unsupported targets,
   when the plugin is absent and for older GEMM-only plugins.
2. Upload each F32 input with `tensor.to_metal()`. A strided input is packed
   in logical order. A tracked input raises `GradientError`. Use `detach()`
   to end eager tracking intentionally. Record `graph.gradients(...)` before
   compilation to execute a first-order backward pass on the GPU.
3. Use `device_plan.run(inputs)` for a synchronous call. Use
   `device_plan.submit(inputs)` to get a job and `job.wait()` to obtain
   completed results. Independent jobs can be in flight together. Bound
   their number to limit live memory. Retained device results can become
   inputs to another run without a round trip.
4. Use `result.download()` to copy into a fresh, untracked host tensor.
   Requesting a Metal plan without a backend, a compile failure, allocation
   failure or execution failure raises `DeviceError`. The caller decides
   whether to run the host plan.

Use `plan.metal_summary()` without a plugin to inspect scheduling. Set
`fuse=false` on both `metal_summary` and `metal` for a comparison with separate
operators. Buffer reuse and compound operations such as Softmax remain active.
`plan.run(inputs, fuse=false)` disables host arithmetic tiling.

| Reading | Meaning |
| --- | --- |
| `operations` | Reachable graph instructions, including metadata operations |
| `steps` | Encoded MPS operations and compute dispatches. One MPS call can issue several hardware kernels |
| `intermediate_bytes` | Sum of logical F32 intermediate writes, including reduction partials. Repeated writes to the same slot count separately |
| `scratch_slots`, `scratch_bytes` | Planned temporary slots and their requested capacities, excluding inputs, outputs, pool slack and driver allocations |
| `allocations`, `reuses`, `cached_bytes` | Process-wide buffer allocations, pool hits and currently idle capacity, shared with eager GEMM |
| `uploaded_bytes`, `downloaded_bytes`, `submissions`, `completed`, `failed`, `steps` | Graph-only transfer and command counters. Take deltas around the workload and wait for all jobs |

The idle pool stores up to 48 buffers and 256 MiB in total. Reuse selects the
smallest fit within 25% slack. Idle contents are
[purgeable](https://developer.apple.com/documentation/metal/reducing-the-memory-footprint-of-metal-apps).
`@tensail.trim_metal_cache()` releases idle buffers, leaving user-held and
in-flight values valid. A later completion may return more buffers. The
pipeline cache and live allocations are separate.

### Verification

To verify actual device execution on a compatible Mac, lower the threshold
for the test process. The native test checks six products from a batched
forward and both gradients, and requires zero fallback. It also requires
that the graph extension is loaded.

```sh
TENSAIL_METAL="$PWD/_build/libtensail_metal.dylib" \
  TENSAIL_METAL_MIN_DIM=1 TENSAIL_TEST_BACKEND=Metal \
  moon test --target native --release --deny-warn
```

The forced threshold is for coverage. Leave it unset for normal use.
To check GPU memory accesses and threadgroup limits, run the same suite
with [Metal Shader Validation](https://developer.apple.com/documentation/xcode/validating-your-apps-metal-shader-usage).
The validation layer instruments shaders, so keep it out of timed runs.

```sh
MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 \
  MTL_SHADER_VALIDATION_REPORT_TO_STDERR=1 MTL_SHADER_VALIDATION_ABORT_ON_FAULT=1 \
  TENSAIL_METAL="$PWD/_build/libtensail_metal.dylib" \
  TENSAIL_METAL_MIN_DIM=1 TENSAIL_TEST_BACKEND=Metal \
  moon test --target native --release --deny-warn
```

Compare resident, unfused and full round-trip timings with the default threshold.

```sh
TENSAIL_METAL="$PWD/_build/libtensail_metal.dylib" \
  moon bench src/metal_bench_test.mbt --target native --release --deny-warn -j 1
```

For repeated deployments, benchmark the actual matrix shapes and compare
both dispatch counts and end-to-end wall time.
