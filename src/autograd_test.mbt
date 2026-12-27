///|
test "row reduction restores the reduced axis before broadcasting" {
  let x = @tensail.tensor([1, 2, 3, 4, 5, 6], [2, 3], requires_grad=true)
  let rows = x.sum(axis=-1)
  assert_eq(rows.to_array(), [6, 15])
  let seed = @tensail.tensor([2, -3], [2])
  assert_eq(rows.backward(seed~).get(x).to_array(), [2, 2, 2, -3, -3, -3])
  let cols = x.mean(axis=0, keepdim=true)
  assert_eq(cols.shape(), [1, 3])
  assert_eq(cols.to_array(), [2.5, 3.5, 4.5])
  let grad = cols.sum().backward().get(x)
  assert_eq(grad.to_array(), [0.5, 0.5, 0.5, 0.5, 0.5, 0.5])
}

///|
test "strided multi-axis reductions, including a negative inner stride" {
  let x = @tensail.tensor(
    [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
    [2, 2, 3],
    requires_grad=true,
  )
  let t = x.flip(-1).permute([2, 0, 1])
  let z = t.sum_axes([0, -1], keepdim=true)
  assert_eq(z.shape(), [1, 2, 1])
  assert_eq(z.to_array(), [21, 57])
  let g = z.backward(seed=@tensail.tensor([2, 3], [1, 2, 1])).get(x)
  assert_eq(g.to_array(), [2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3])
  assert_eq(t.mean_axes([0, 1]).to_array(), [5, 8])
  assert_true(failure(() => x.sum_axes([1, -2])) is @tensail.ShapeError(_))
  let e = @tensail.ones([2, 0, 3])
  assert_eq(e.sum(axis=1).to_array(), [0, 0, 0, 0, 0, 0])
  assert_true(e.mean().item().is_nan())
}

///|
test "broadcasts on either side, reduction back to the original shapes" {
  let x = @tensail.tensor([1, 2, 3, 4], [2, 1, 2], requires_grad=true)
  let b = @tensail.tensor([2, 4, 8], [3, 1], requires_grad=true)
  let y = x.mul(b).add(b).sub(x)
  assert_eq(y.shape(), [2, 3, 2])
  assert_eq(y.to_array(), [3, 4, 7, 10, 15, 22, 5, 6, 13, 16, 29, 36])
  let grads = y.sum().backward()
  assert_eq(grads.get(x).shape(), [2, 1, 2])
  assert_eq(grads.get(x).to_array(), [11, 11, 11, 11])
  assert_eq(grads.get(b).shape(), [3, 1])
  assert_eq(grads.get(b).to_array(), [14, 14, 14])
  let div = x.div(b).sum().backward()
  assert_eq(div.get(x).to_array(), [0.875, 0.875, 0.875, 0.875])
  assert_eq(div.get(b).to_array(), [-2.5, -0.625, -0.15625])
  assert_true(
    failure(() => x.add(@tensail.zeros([3, 3]))) is @tensail.ShapeError(_),
  )
  assert_true(failure(() => x.mul(b.cast(F64))) is @tensail.DTypeError(_))
}

///|
test "shared DAG, repeated backward, detach, retained intermediates and micro-batches" {
  let x = @tensail.scalar(3, dtype=F64, requires_grad=true)
  let a = x.mul(x)
  let z = a.mul(x).add(a).add(a.detach())
  assert_eq(z.item(), 45)
  let grads = z.backward()
  assert_eq(grads.get(x).item(), 33)
  assert_true(grads.find(a) is None)
  assert_false(grads.get(x).requires_grad())
  let again = z.backward(retain_intermediates=true)
  assert_eq(again.get(x).item(), 33)
  assert_eq(again.get(a).item(), 4)
  assert_eq(grads.add(again).get(x).item(), 66)
  assert_true(again.find(x.detach().track()) is None)
  assert_true(failure(() => z.detach().backward()) is @tensail.GradientError(_))
  assert_eq(x.cast(F32).scale(2).backward().get(x).dtype(), F64)
}

///|
test "non-scalar outputs require a matching seed" {
  let x = @tensail.ones([2], requires_grad=true)
  assert_true(failure(() => x.backward()) is @tensail.GradientError(_))
  assert_true(
    failure(() => x.backward(seed=@tensail.scalar(1)))
    is @tensail.GradientError(_),
  )
  assert_true(
    failure(() => x.backward(seed=x.cast(F64))) is @tensail.DTypeError(_),
  )
  assert_false(x.backward(seed=x).get(x).requires_grad())
}

///|
test "backward walks a long graph without recursion" {
  let x = @tensail.scalar(1, requires_grad=true)
  let mut y = x
  for _ in 0..<10000 {
    y = y.shift(1)
  }
  assert_eq(y.backward().get(x).item(), 1)
}
