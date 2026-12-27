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
order. `compile` takes a snapshot with the requested output order. The same
plan accepts all F32 or all F64 inputs on the host. `metal_summary()` works
on every target. A device is needed only for the last block of this example.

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
