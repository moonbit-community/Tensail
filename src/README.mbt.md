# Tensors and gradients

Import `"ZSeanYves/tensail"` in `moon.pkg`. These examples use its default
alias `@tensail`. All dimensions, strides and indices count elements.

## From a tensor to a gradient

A scalar has shape `[]`. A one-element output can seed its own backward pass.
Pass a matching tensor as `seed` to compute other vector-Jacobian products.

```mbt check
///|
test "a shared input contributes twice" {
  let x = @tensail.tensor([1, 2, 3, 4], [2, 2], requires_grad=true)
  let loss = x.matmul(x.t()).sum()
  assert_eq(loss.item(), 52)
  let grads = loss.backward()
  assert_eq(grads.get(x).to_array(), [8, 12, 8, 12])
}
```

## Storage and views

Input data and shape are copied. Querying `shape()`, `strides()` or
`to_array()` gives the caller its own copy. Transpose, broadcast and slicing
can reuse storage. Use `view` when copying is unacceptable. Use `reshape`
to accept a copy if the requested view crosses a stride discontinuity.

```mbt check
///|
test "views keep their base allocation" {
  let x = @tensail.arange(6).reshape([2, 3])
  let y = x.t().flip(0)
  assert_true(y.shares_storage(x))
  assert_eq(y.strides(), [-1, 3])
  assert_eq(y.at([-1, -1]), 3)
  let flat = y.reshape([-1])
  assert_eq(flat.to_array(), [2, 5, 1, 4, 0, 3])
  assert_false(flat.shares_storage(x))
}
```

## Precision, broadcasting and micro-batches

The default storage type is `F32`. Choose `dtype=F64` for wider storage.
`F16` (IEEE binary16) and `BF16` use two bytes per element. Compact eager
products widen their operands and round the output back to its storage
dtype. A mixed plan can retain Float32 outputs.
When upgrading exhaustive matches, include the new `DType` cases `F16`
and `BF16` and the new `TensorError` case `CaptureError`. The default
storage format remains `F32`.

Operands of a binary operation must agree in precision. Use `cast` to
convert explicitly. Broadcast axes align from the right. Backward sums
the contributions along expanded dimensions.

```mbt check
///|
test "two seeded passes add by leaf identity" {
  let bias = @tensail.zeros([2], dtype=F64, requires_grad=true)
  let x = @tensail.ones([3, 2]).cast(F64)
  let y = x.add(bias)
  let a = y.backward(seed=x)
  let b = y.backward(seed=x.scale(2))
  assert_eq(a.add(b).get(bias).to_array(), [9, 9])
  assert_false(y.detach().requires_grad())
  assert_true(a.find(y) is None)
}
```

Gradients are local to each call. Keep the original leaf for lookup.
`track()` preserves an existing graph. `detach().track()` makes an independent
leaf. Pass `retain_intermediates=true` to inspect non-leaf gradients. Backward
does not record a second graph.

## Masks, action indices and contractions

An `Indices` tensor stores exact integers. Use `gather` for one or more
actions per observation. Repeated indices add gradients at their source.

```mbt check
///|
test "gather per-row values and form a Gram matrix" {
  let q = @tensail.arange(6).reshape([2, 3]).track()
  let actions = @tensail.indices([1, 1, 2, 0], [2, 2])
  let chosen = q.gather(1, actions)
  assert_eq(chosen.to_array(), [1, 1, 5, 3])
  let grads = chosen.sum().backward()
  assert_eq(grads.get(q).to_array(), [0, 2, 0, 1, 0, 1])
  let gram = @tensail.einsum("ik,jk->ij", [q, q])
  assert_eq(gram.to_array(), [5, 14, 14, 50])
}
```

`masked_fill(mask, value)` replaces true positions.
`masked_softmax(mask)` assigns probability only to true positions. A fully
masked row has zero probability and zero derivative.

## Linear systems

`solve` accepts a vector or a matrix of right-hand sides. Batch axes broadcast.
Explicitly add a final singleton dimension to pass a batch of column vectors.
For a positive-definite system, the Cholesky factor can serve many solves.

```mbt check
///|
test "reuse a lower triangular factor" {
  let a = @tensail.tensor([4, 2, 2, 5], [2, 2], dtype=F64)
  let b = @tensail.tensor([8, 12], [2, 1], dtype=F64)
  let l = a.cholesky()
  let x = l.t().solve_triangular(l.solve_triangular(b), upper=true)
  assert_true(x.sub(a.solve(b)).norm_value() < 1.0e-12)
  assert_true(a.matmul(x).sub(b).norm_value() < 1.0e-12)
}
```

## Fixed-shape programs

Use `Graph` to record repeated work explicitly. Inputs keep their declaration
order. `compile` takes a snapshot with the requested output order. An ordinary
plan accepts inputs of one common floating type on the host.
`metal_summary()` works on every target. A device is needed only for the last block of this example.

```mbt check
///|
test "compile once and keep the inputs resident" {
  let g = @tensail.Graph()
  let x = g.input([2, 3])
  let bias = g.input([3])
  let scores = x.add(bias).scale(0.5).relu()
  let p = g.compile([scores])
  let a = @tensail.arange(6).reshape([2, 3])
  let b = @tensail.tensor([-1, 1, 2], [3])
  let expected = p.run([a, b])[0]
  assert_eq(expected.to_array(), [0, 1, 2, 1, 2.5, 3.5])
  assert_eq(p.metal_summary().steps, 1)
  assert_eq(p.metal_summary(fuse=false).steps, 3)
  if @tensail.metal_metrics() is Some(_) {
    let compiled = p.metal()
    let inputs = [a.to_metal(), b.to_metal()]
    let job = compiled.submit(inputs)
    let result = job.wait()[0]
    assert_eq(result.download().to_array(), expected.to_array())
  }
}
```

`compiled.run(inputs)` combines submission and waiting. Its outputs are
immutable device tensors. To run several independent batches, submit each
one and wait when its results are needed. Keep the number in flight bounded.
Uploading a tracked tensor raises `GradientError`. Downloading creates a
fresh untracked tensor. See [backend setup and counters](../docs/backends.md).

## Record a backward pass

On a host, `p.run` with tracked inputs preserves eager gradient edges.
For a reusable update, record gradients as expressions. Each returned
gradient is detached, just like a value from `Tensor.backward()`.
This example minimizes the mean square of a two-element vector. Its
gradient equals the vector itself, so each step halves the parameters.

```mbt check
///|
test "compose two first-order updates into one plan" {
  let g = @tensail.Graph()
  let w = g.input([2])
  let loss = w.square().mean()
  let dw = g.gradients(loss, [w])[0]
  let update = g.compile([w.sub(dw.scale(0.5))])
  let once = g.apply(update, [w])[0]
  let twice = g.apply(update, [once])[0]
  let block = g.compile([twice])
  let start = @tensail.tensor([4, -8], [2])
  assert_eq(block.run([start])[0].to_array(), [1, -2])
  if @tensail.metal_metrics() is Some(_) {
    let program = block.metal()
    let first = program.run([start.to_metal()])
    let second = program.run(first)
    assert_eq(second[0].download().to_array(), [0.25, -0.5])
  }
}
```

`apply` records a copy of the plan at the supplied expressions. For long
loops, reuse a compiled block of a few iterations. `Expr.detach()` stops
gradients through a branch without copying its device storage. A
non-scalar objective needs a matching `seed` in `g.gradients`.

## Capture and dynamic shapes

`capture(samples, forward)` records the operations of one synchronous
forward and returns a fixed-shape `Plan`. Use `DynamicPlan::capture` to
repeat this process only on a new shape signature. `Fixed` fixes one axis,
`Symbol` binds a nonnegative size and `Bounded` adds inclusive limits.
A name shared by two axes enforces equality. The default cache capacity
is eight signatures with least-recently-used eviction.

```mbt check
///|
test "capture a projection with changing batch sizes" {
  let project = @tensail.DynamicPlan::capture(
    [[Bounded("B", 1, 128), Fixed(3)], [Fixed(2), Fixed(3)]],
    xs => [xs[0].linear(xs[1]).relu()],
  ).autocast(F16)
  let w = @tensail.ones([2, 3])
  for batch in [2, 5, 2] {
    let x = @tensail.ones([batch, 3])
    let y = project.run([x, w])[0]
    assert_eq(y.shape(), [batch, 2])
    assert_eq(y.dtype(), F32)
    assert_eq(y.at([0, 0]), 3.0)
  }
  assert_eq(project.stats().misses, 2L)
  assert_eq(project.stats().hits, 1L)
  if @tensail.metal_metrics() is Some(_) {
    let executable = project.metal([[2, 3], [2, 3]], compact=[1])
    let x = @tensail.ones([2, 3]).to_metal()
    let weight = w.cast(executable.input_dtypes()[1]).to_metal()
    assert_eq(executable.run([x, weight])[0].download().at([0, 0]), 3.0)
  }
}
```

Supply every changing tensor as an argument. The callback must be pure.
The constructors `scalar`, `full`, `zeros` and `ones` record uniform constants.
Use the sample dtype for these constants (F32 for a graph with no inputs).
When rebinding a plan to a new precision, constants follow the inputs.
Pass trainable values as arguments so they keep their identity.
Branching on input dimensions works because the full signature is checked
on every reuse. Reading tensor data, dtype, strides or tracking status,
explicit casts and unsupported dependencies can cause
`CaptureError`. Ordinary host effects and mutable closure state cannot be
tracked or rolled back. The recorder holds one synchronous scope
per runtime and rejects nested capture.

`prepare` performs an eager trace on the first visit to a signature. It
allows device pipelines to be compiled before timing a loop. For a purely
symbolic builder with no sample execution, call `DynamicPlan` directly.

```mbt check
///|
test "resolve and differentiate a symbolic batch without sample tensors" {
  let mse = @tensail.DynamicPlan(
    [[Symbol("n"), Fixed(4)], [Symbol("n"), Fixed(4)]],
    (_, xs) => [xs[0].sub(xs[1]).square().mean()],
  ).with_gradients([0])
  let snapshot = mse.specialize([[8, 4], [8, 4]])
  assert_eq(snapshot.output_shapes(), [[], [8, 4]])
  mse.clear_cache()
  let ys = snapshot.run([@tensail.ones([8, 4]), @tensail.zeros([8, 4])])
  assert_eq(ys[1].at([0, 0]), 0.0625)
}
```

## Index inputs and replay keys

`capture_indexed` records independent floating and integer arguments.
Use the callback's index arguments, even when two sample grids have the
same contents. The grids participate in shape checks and stay out of
the gradient list. `take(axis, ids)` replaces the axis by the index shape.
`gather` and `scatter_add` use a same-rank grid. Duplicate destinations
accumulate in logical order. Use `Graph::index_input` in symbolic code.

```mbt check
///|
test "sample token IDs and replay a stochastic embedding block" {
  let key = @tensail.RandomKey(42UL)
  let ids = key.randint([2, 4], 16)
  let table = @tensail.ones([16, 5])
  let plan = @tensail.capture_indexed([table], [ids], (xs, grids) => {
    [xs[0].embedding(grids[0]).dropout(0.5).mean(axis=1)]
  })
  let y = plan.run([table], indices=[ids], key~)[0]
  assert_eq(y.shape(), [2, 5])
  if @tensail.metal_metrics() is Some(_) {
    let gpu = plan.metal()
    let tokens = key.randint_metal([2, 4], 16)
    let result = gpu.run([table.to_metal()], indices=[tokens], key~)
    assert_eq(result[0].download().to_array(), y.to_array())
  }
}
```

Use `DynamicPlan::capture_indexed` or `DynamicPlan::indexed` for changing
shapes. Dimension names apply across both lists. Pass `indices=` to
`prepare` or `run` and `index_shapes=` to `specialize` or `metal`.
An uploaded grid retains its exact Int32 bounds. Device-generated grids
carry a conservative range. A grid from `logits.argmax(axis=-1)` can
index a table with at least as many rows as the logits have classes.
`argmin`, `argmax`, `topk`, `sort` and `argsort` are standalone operations
on `MetalTensor`. They wait for completion and leave outputs on the GPU.

Each replay with `rand`, `randn` or active dropout needs a `RandomKey`.
Reusing the key reproduces the draws. Use `key.advance()` for a new
invocation. A joint backward recomputes the forward mask. Capture leaves
the eager generator untouched. Omit `rng` and `requires_grad=true` when
capturing `rand` or `randn`. Integer samples use a separate counter range.
Weighted categorical sampling with `multinomial` remains eager. Sample
before capture and pass the resulting grid as an index input.

## Precision policy

`plan.autocast(F16)` and `plan.autocast(BF16)` round matrix and convolution operands and
use Float32 inputs, accumulation and results. Bias, residuals, reductions
and normalization stay wide. The original plan is unchanged. A compact
tensor created with `x.cast(BF16)` instead changes its physical storage.

- `plan.autocast(F16).with_gradients([0])` differentiates the rounded forward
  with a straight-through derivative for rounding. The incoming cotangent
  stays wide. The opposite operand retains its rounded forward value.
- `plan.with_gradients([0]).autocast(F16)` also rounds operands of backward
  matrix products and convolutions. Gradients are appended in the requested input order.
  See the [training example](optim/README.mbt.md#mixed-precision-training).
- For a manual seed, pass `seed=true` on a fixed plan or a seed shape
  contract on a dynamic plan. The seed is always the last positional input
  and must match the differentiated output exactly.
