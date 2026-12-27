///|
fn assert_close(
  actual : @tensail.Tensor,
  expected : ArrayView[Double],
  atol~ : Double = 1.0e-6,
  rtol~ : Double = 1.0e-5,
) -> Unit raise {
  assert_eq(actual.numel(), expected.length())
  for i, got in actual.to_array() {
    let want = expected[i]
    assert_true(
      got == want ||
      (want.is_finite() && (got - want).abs() <= atol + rtol * want.abs()),
      msg="element \{i}: got \{got}, expected \{want}",
    )
  }
}

///|
/// Compare a nonuniform VJP with a centered finite difference. Nonuniform
/// weights catch accidental axis permutations that a sum loss can hide.
fn gradcheck(
  data : Array[Double],
  shape : Array[Int32],
  f : (@tensail.Tensor) -> @tensail.Tensor raise @tensail.TensorError,
  atol~ : Double = 2.0e-6,
) -> Unit raise {
  let x = @tensail.tensor(data, shape, dtype=F64, requires_grad=true)
  let y = f(x)
  let seed = @tensail.generate(
    y.shape(),
    i => (i * 7 % 13 - 5).to_double() / 7.0,
    dtype=F64,
  )
  let grad = y.backward(seed~).get(x)
  assert_eq(grad.shape(), shape)
  let h = 1.0e-6
  let finite = Array::makei(data.length(), i => {
    let values = data.copy()
    values[i] += h
    let hi = f(@tensail.tensor(values, shape, dtype=F64)).mul(seed).sum().item()
    values[i] = data[i] - h
    let lo = f(@tensail.tensor(values, shape, dtype=F64)).mul(seed).sum().item()
    (hi - lo) / (2.0 * h)
  })
  assert_close(grad, finite, atol~, rtol=2.0e-5)
}

///|
test "finite differences through broadcasts, aliases and strided matmul" {
  let data = [0.2, 0.5, 0.9, 0.7, 1.1, 1.5]
  gradcheck(data, [2, 3], x => {
    let a = x.flip(0).unsqueeze(1)
    let b = x.select(1, 1).unsqueeze(-1)
    a.div(b).mul(a).add(b).sub(a)
  })
  gradcheck(data, [2, 3], x => x.t().matmul(x.flip(-1)).mean(axis=-1))
  gradcheck(data, [2, 1, 3], x => {
    let rhs = @tensail.linspace(-1, 1, 18, dtype=F64).reshape([1, 3, 3, 2])
    x.unsqueeze(1).matmul(rhs)
  })
}

///|
test "normalization on a suffix of a non-contiguous input" {
  let data = [0.2, 0.5, 0.6, 2.1, 1.7, 1.2, -0.4, 1.0, 0.0, -0.8, 1.1, -0.7]
  gradcheck(data, [2, 2, 3], x => x.t().layer_norm([3, 2]))
  gradcheck(data, [2, 2, 3], x => x.flip(1).rms_norm([3]))
  let constant = @tensail.full([2, 3], 7.0, requires_grad=true)
  let normalized = constant.layer_norm([3])
  assert_eq(normalized.to_array(), [0, 0, 0, 0, 0, 0])
  assert_eq(normalized.sum().backward().get(constant).to_array(), [
    0, 0, 0, 0, 0, 0,
  ])
  assert_true(failure(() => constant.layer_norm([2])) is @tensail.ShapeError(_))
}

///|
test "masked softmax gradients for partially masked columns and a fully masked row" {
  let data = [0.8, -1.2, 0.7, 0.0, 0.6, 1.1, 0.3, 0.9, -0.5]
  let mask = @tensail.causal_mask(3, 3, diagonal=-1)
  gradcheck(data, [3, 3], x => x.masked_softmax(mask))
  gradcheck(data, [3, 3], x => x.masked_softmax(mask, axis=0))
  let cache = @tensail.causal_mask(2, 4, diagonal=2)
  assert_eq(cache.to_array(), [true, true, true, false, true, true, true, true])
  let bad = @tensail.zeros([2, 2])
  assert_true(failure(() => bad.masked_softmax(mask)) is @tensail.ShapeError(_))
}
