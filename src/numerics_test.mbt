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
      got == want || (got - want).abs() <= atol + rtol * want.abs(),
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
