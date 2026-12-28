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

Eager Float32 matrix products can offload synchronously. A compiled plan
can keep Float32 and compact operands on the GPU and execute several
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

For ordinary tensors a matrix product is eligible when **each** of M, N and K
is divisible by 32 and at least `TENSAIL_METAL_MIN_DIM` (default 3072).
Other shapes use CPU BLAS. [Metal validation](precision-benchmarks.zh-CN.md)
caught MPS reading past the last row or column on partial tiles, even
with the recommended row pitch. A batched product is considered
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
2. Upload inputs with `tensor.to_metal()`. Plans default to F32. A strided input is packed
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
| `intermediate_bytes` | Sum of planned intermediate writes in four-byte words, including rounded-up half buffers and reduction partials, reported in bytes. Repeated writes to the same slot count separately |
| `scratch_slots`, `scratch_bytes` | Planned temporary slots and their requested capacities, excluding inputs, outputs, pool slack and driver allocations |
| `allocations`, `reuses`, `cached_bytes` | Process-wide buffer allocations, pool hits and currently idle capacity, shared with eager GEMM |
| `uploaded_bytes`, `downloaded_bytes`, `submissions`, `completed`, `failed`, `steps` | Graph-only transfer and command counters. Take deltas around the workload and wait for all jobs |

The idle pool stores up to 256 buffers and 256 MiB in total. Reuse selects the
smallest fit within 25% slack. Idle contents are
[purgeable](https://developer.apple.com/documentation/metal/reducing-the-memory-footprint-of-metal-apps).
`@tensail.trim_metal_cache()` releases idle buffers, leaving user-held and
in-flight values valid. A later completion may return more buffers. The
pipeline cache and live allocations are separate.

### Integer grids, random draws and convolution

- Declare `graph.index_input(shape)` or call `capture_indexed`. Pass a
  separate `indices=[ids.to_metal()]` to `run` or `submit`. Indices are
  exact Int32 words, excluded from positional floating inputs, gradients
  and autocast. Each grid is checked against all live uses before submission.
  `take`, `gather`, `scatter_add` and `embedding` support duplicate indices.
- `argmin`, `argmax`, `argsort`, `sort` and `topk` also run directly on a
  `MetalTensor`. These calls complete synchronously and produce resident
  index buffers. A generated grid keeps a conservative range, so a narrower
  consumer may reject even a particular sample that happens to fit.
- For captured `rand`, `randn` or active dropout, pass `key=` to each replay.
  A standalone stochastic plan uploads a 16-byte key once per submission.
  `key.randint_metal(shape, high)` makes resident Int32 samples in a
  separate command. See the [executable examples](../src/README.mbt.md#index-inputs-and-replay-keys).
- `conv2d` and `conv_transpose2d` use NCHW tensors. Convolutions, their
  input and weight derivatives, `unfold2d`, `fold2d` and 2D pooling have
  Metal kernels. Convolution avoids a full patch matrix. Filter gradients
  may use a second reduction dispatch and up to 4 MiB of shared scratch.
  This limit applies to filter partials only. See [operator design and measurements](metal-operators.zh-CN.md).

### Compact operands and dynamic plans

`plan.autocast(F16)` and `plan.autocast(BF16)` share rounded operands of
matrix products and convolutions. The public result is F32. The device pipeline uses
half-sized operand buffers. Its measured performance depends on shape,
device and whether packing happens in every submission.

- `@tensail.metal_compact_available()` reports the optional precision
  extension. With that extension, a host F16 or BF16 tensor can be uploaded
  directly. Downloads preserve the bit pattern. F64 requires a host cast.
- Request compact bindings with `plan.metal(compact=[1])` for a weight at
  input 1. Inspect `device_plan.input_dtypes()` and cast each host input
  to its required format before upload. The compiler keeps an input wide
  when any consumer needs the original, when it is returned directly, or
  when the plugin lacks support. A mismatched binding raises `DTypeError`.
- `device_plan.summary()` describes the actual compiled schedule with
  eligible packing steps removed. `plan.metal_summary()` assumes ordinary
  F32 bindings and works without a device. Shapes, dtype and step counts
  do not imply a speedup. See [measurements](precision-benchmarks.zh-CN.md).
- Resident F32 products can use MPS for compatible batches when all three
  dimensions are multiples of 32 after any batch folding. All other shapes
  stay on the GPU. On compatible Apple GPUs running macOS 14 or newer the
  extension uses SIMD-group matrix instructions for matching operand types
  with at least 32 rows and columns and a positive inner dimension. The
  kernel handles partial tiles and uses Float32 accumulators. The general
  tiled kernel covers smaller matrices, different operand formats and
  older devices. The original graph plugin accepts F32 bindings and uses
  shader packing.
- A short `softmax(Q Kᵀ) V` can run in one dispatch, including causal
  masking, query or score scaling, and operand rounding. This needs
  identical batch shapes, head width 32, 64 or 128, up to eight queries
  per batch (64 total) and 1–2048 keys. If a score or probability has
  another reader, the schedule keeps it. See the [fusion tests](../src/attention_fusion_test.mbt).
- `DynamicPlan.metal(shapes)` reuses a compiled specialization. For an
  automatically captured program, call `prepare(samples)` or `run(samples)`
  first for each new shape. A symbolic builder can compile from shapes
  alone. Eviction drops the cache reference without cancelling live jobs.
  See [capture examples](../src/README.mbt.md#capture-and-dynamic-shapes).

This is framework-level tracing. The Metal runtime encodes a fresh command
buffer on each nonempty submission. CUDA execution and hardware CUDA Graph
capture have not been implemented.

### Resident training

See the [classifier example](../src/optim/README.mbt.md#resident-metal-training)
and [implementation notes and measurements](metal-training.zh-CN.md).
`Optimizer::metal` and `Optimizer::metal_indexed` require the graph extension.
Start with Float32 parameters and Float32 data. Use `metal_indexed` to pass
Int32 tokens or labels. Autocast optionally narrows forward and backward
matrix and convolution operands. The learning rate, scale, clipping and optimizer state do
not require transfers of weight or gradient arrays between steps.

`MetalTrainer::run` submits one command per batch and reads a single 32-byte
report at the end. It checks every command, including earlier commands in
the same run. A hard error leaves the previous session state intact.
Warm the shape cache and upload the data before measuring transfer counters.
An explicit `sync()` publishes weights, slots and the next optional random
key to the host optimizer. Use `key=@tensail.RandomKey(seed)` for a new
stochastic run. The GPU advances it for each stochastic batch, including
skipped updates. Restore the checkpoint and omit `key` to continue.
Program capture, compilation and driver work still use the CPU.

```sh
TENSAIL_METAL="$PWD/_build/libtensail_metal.dylib" \
  moon bench src/optim/metal_bench_test.mbt --target native --release
TENSAIL_METAL="$PWD/_build/libtensail_metal.dylib" \
  moon bench src/metal_ops_bench_test.mbt --target native --release
```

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
