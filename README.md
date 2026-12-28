# Tensail

[![CI](https://github.com/moonbit-community/Tensail/actions/workflows/ci.yml/badge.svg)](https://github.com/moonbit-community/Tensail/actions/workflows/ci.yml) · [MIT](LICENSE) · [简体中文](README.zh-CN.md)

Tensail is a dense tensor and training library for MoonBit. It supports
strided F16, BF16, F32 and F64 tensors, first-order reverse-mode differentiation,
neural network layers, policy distributions and checkpointable optimizers.
Capture ordinary tensor functions or build explicit graphs. Reusable plans
run on the host and can compile to Metal on macOS.
The MoonBit module depends only on core.

**[Tensor guide](src/README.mbt.md) · [Backend setup](docs/backends.md) · [Architecture and source study (中文)](docs/architecture.zh-CN.md) · [Measurements (中文)](docs/benchmarks.zh-CN.md)**

## Run a fixed-shape program

```moonbit
///|
fn main {
  let g = @tensail.Graph()
  let x = g.input([2, 3])
  let bias = g.input([3])
  let p = g.compile([x.add(bias).scale(0.5).relu()])
  let a = @tensail.arange(6).reshape([2, 3])
  let b = @tensail.tensor([-1, 1, 2], [3])
  println(p.run([a, b])[0].at([1, 2])) // 3.5
  if @tensail.metal_metrics() is Some(_) {
    let program = p.metal()
    let result = program.run([a.to_metal(), b.to_metal()])
    println(result[0].download().at([1, 2])) // 3.5
  }
}
```

Use the default import alias `@tensail` for this snippet. Compile outside
the loop and keep inputs on the device for repeated work. See the
[executable guide](src/README.mbt.md#fixed-shape-programs) for submission,
symbolic gradients and composing updates. The [GPU design study](docs/gpu.zh-CN.md)
and [M4 measurements](docs/gpu-benchmarks.zh-CN.md) are available in Chinese.

## Capture a forward with variable batch sizes

```moonbit
///|
fn main {
  let project = @tensail.DynamicPlan::capture(
    [[Bounded("batch", 1, 128), Fixed(3)], [Fixed(2), Fixed(3)]],
    xs => [xs[0].linear(xs[1]).relu()],
  ).autocast(F16)
  let w = @tensail.ones([2, 3])
  for n in [2, 5, 2] {
    let y = project.run([@tensail.ones([n, 3]), w])[0]
    println(y.at([0, 0])) // 3
  }
  println(project.stats().misses) // 2
}
```

The callback runs on new shapes. Each cache hit reuses a fixed plan and
binds the current tensors. Here the operands are rounded to FP16 and the
result stays Float32. Use [`nn.compile`](src/nn/README.mbt.md#capture-a-module)
to rebind a module's parameters automatically. The [training guide](src/optim/README.mbt.md#mixed-precision-training)
shows a cached forward and backward with dynamic loss scaling.

[Capture, precision and CUDA source study (中文)](docs/execution.zh-CN.md) · [Performance measurements (中文)](docs/precision-benchmarks.zh-CN.md)

## Train on Apple GPUs

With the [macOS Metal plugin](docs/backends.md), use
[`optimizer.metal`](src/optim/README.mbt.md#resident-metal-training)
to capture a scalar loss. Each batch runs the
forward pass, backward pass, global norm clipping and SGD, Adam or AdamW
update in one command buffer. Parameters and optimizer state stay on the
device. Call `trainer.sync()` before host evaluation or checkpointing.

Use `optimizer.metal_indexed` for Int32 token IDs and class labels.
Pass `key=@tensail.RandomKey(42UL)` to train with dropout. The next key
is saved with the optimizer after sync. For a convolutional classifier,
add `--cnn` to the digits example below.

After [building the plugin](docs/backends.md#optional-metal-on-macos), run
150 training steps on Metal. The synced classifier predicts `[0, 1, 1, 0]`.

```sh
TENSAIL_METAL="$PWD/_build/libtensail_metal.dylib" \
  moon run src/examples/xor --target native --release -- --metal
```

The [handwritten digits example](src/examples/digits/main.mbt) trains on
[UCI data](https://doi.org/10.24432/C50P49) with a smaller final batch and
resumes from a checkpoint. See the [data and run commands](docs/metal-training.zh-CN.md#手写数字分类与中途恢复).
The [design and M4 measurements (中文)](docs/metal-training.zh-CN.md)
cover dynamic batches, mixed precision, overflow recovery and comparisons
with MLX and PyTorch MPS. See the [operator study (中文)](docs/metal-operators.zh-CN.md)
for on-device indexing, sampling, convolution and cross-operator fusion.

## Run a training example

Use a recent [MoonBit toolchain](https://www.moonbitlang.com/download/).
Development and local checks used MoonBit 1.0 RC3. Native is the preferred target.

```sh
git clone https://github.com/moonbit-community/Tensail.git
cd Tensail
moon test --target native
moon run src/examples/xor --target native --release
moon run src/examples/ppo --target native --release
```

[XOR](src/examples/xor/main.mbt) trains a small classifier.
[CartPole PPO](src/examples/ppo) runs the environment, samples actions,
estimates advantages and updates a shared actor-critic network entirely in
MoonBit. It trains three seeds for 49,152 environment steps each.
To export trained actors as SafeTensors, supply a fresh existing directory.

```sh
mkdir -p _build/actors
moon run src/examples/ppo --target native --release -- --export-dir "$PWD/_build/actors"
```

Evaluate a saved policy in MoonBit without retraining it.

```sh
moon run src/examples/ppo --target native --release -- --eval "$PWD/_build/actors/actor-7.safetensors"
```

Existing weight files are never overwritten. See the
[evaluation protocol](docs/benchmarks.zh-CN.md#cartpole-ppo) for shape,
key names, seeds and independent Gymnasium checks.

## Use a checkout from your application

The module name is `ZSeanYves/tensail`. The `0.1.0` in this example refers to
the local module version. A [MoonBit workspace](https://docs.moonbitlang.com/en/latest/toolchain/moon/workspace.html)
resolves the checkout without a registry release.

```text
lab/
├── moon.work
├── Tensail/          # git clone
└── demo/
    ├── moon.mod
    ├── moon.pkg
    └── main.mbt
```

**`lab/moon.work`**

```text
members = ["./Tensail", "./demo"]
```

**`lab/demo/moon.mod`**

```text
name = "local/demo"
version = "0.1.0"

import {
  "ZSeanYves/tensail@0.1.0",
}
```

**`lab/demo/moon.pkg`**

```text
import {
  "ZSeanYves/tensail" @ts,
}

pkgtype(kind: "executable")
```

**`lab/demo/main.mbt`**

```moonbit
///|
fn main {
  let x = @ts.tensor([1, 2, 3, 4], [2, 2], requires_grad=true)
  let loss = x.matmul(x.t()).sum()
  println(loss.item()) // 52
  println(loss.backward().get(x).at([0, 1])) // 12
}
```

Run `moon run demo --target native --release` from `lab/`.
The output is `52` and `12`. The [tensor guide](src/README.mbt.md) explains
why a shared input contributes twice.

## Packages

| Import | Examples and public interface |
| --- | --- |
| `ZSeanYves/tensail` | [Views, broadcasts, gradients, indexing, einsum and linear systems](src/README.mbt.md) · [API](src/pkg.generated.mbti) |
| `ZSeanYves/tensail/nn` | [Linear, convolution, pooling, embedding, normalization, attention and losses](src/nn/README.mbt.md) · [API](src/nn/pkg.generated.mbti) |
| `ZSeanYves/tensail/optim` | [SGD, Adam, AdamW, clipping and resume](src/optim/README.mbt.md) · [API](src/optim/pkg.generated.mbti) |
| `ZSeanYves/tensail/distributions` | [Masked categorical and reparameterized normal policies](src/distributions/README.mbt.md) · [API](src/distributions/pkg.generated.mbti) |
| `ZSeanYves/tensail/safetensors` | [F16/BF16/F32/F64 weight exchange](src/safetensors/README.mbt.md) · [API](src/safetensors/pkg.generated.mbti) |

The guides contain executable tests. Tensors are immutable. Gradients are
returned by `backward`, so separate passes do not share a gradient buffer.
A successful optimizer step replaces each parameter's leaf. Recompute
the forward pass to obtain fresh gradients for the next step.

## Execution and scope

- The native CPU path can load Accelerate on macOS or LP64 OpenBLAS on
  supported Linux systems. `TENSAIL_BLAS=off` selects portable kernels.
  JS, Wasm and Wasm GC also use the portable implementation.
- The optional [Metal plugin](docs/backends.md) supports synchronous offload
  of large F32 matrix products and explicit device-resident plans. Mixed
  plans can keep eligible FP16 or BF16 operands on the device. See the
  [GPU design study](docs/gpu.zh-CN.md) for fusion and buffer reuse.
- [Automatic capture](src/README.mbt.md#capture-and-dynamic-shapes) covers a
  subset of pure tensor operations. Only shape-dependent branching is
  supported. The cache specializes on exact shapes and has a configurable
  size limit. Sparse storage, higher-order gradients, CUDA execution and
  distributed execution remain outside the current scope.

On one Apple M4, a 1024×4096 chain of five pointwise operations took
**0.608 ms** on resident Metal inputs, **1.57 ms** including transfers
and **1.75 ms** with a tiled host plan. A 64×64 two-layer network took
**15.6 µs** on the CPU and **208 µs** on resident Metal inputs.
See the [five-run measurements](docs/gpu-benchmarks.zh-CN.md) and
[earlier eager and training comparisons](docs/benchmarks.zh-CN.md).

## Development

```sh
moon fmt --check
moon info
moon check --target all --deny-warn
moon test --target all --deny-warn
moon test --target all --release --deny-warn
moon bench --target native --release --deny-warn --jobs 1
```

CI checks the native backend on macOS, Linux and Windows. Linux also runs
the JS and WebAssembly tests. The [optional peer comparison](benchmarks/peers)
is an isolated workspace with its own dependencies. It is excluded from
the package and regular test suite.
