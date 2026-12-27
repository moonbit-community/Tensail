///|
test "concatenation with a repeated input and a strided view" {
  let x = @tensail.arange(6).reshape([2, 3]).track()
  let t = @tensail.cat([x, x.flip(1), x.narrow(1, 1, 0)], axis=-1)
  assert_eq(t.shape(), [2, 6])
  assert_eq(t.to_array(), [0, 1, 2, 2, 1, 0, 3, 4, 5, 5, 4, 3])
  let parts = t.split([3, 0, 3], axis=1)
  assert_true(parts[0].shares_storage(t))
  assert_eq(parts[2].to_array(), x.flip(1).to_array())
  let g = t.backward(seed=@tensail.arange(12).reshape([2, 6]))
  assert_eq(g.get(x).to_array(), [5, 5, 5, 17, 17, 17])
  let y = @tensail.stack(x.unbind(axis=1), axis=-1)
  assert_eq(y.to_array(), x.to_array())
  assert_eq(y.sum().backward().get(x).to_array(), [1, 1, 1, 1, 1, 1])
  assert_true(failure(() => @tensail.cat([x, x.t()])) is @tensail.ShapeError(_))
  assert_true(failure(() => x.split([1])) is @tensail.ShapeError(_))
  assert_true(failure(() => @tensail.stack([])) is @tensail.ShapeError(_))
}

///|
test "dispersion and scaled norms retain small differences and finite magnitudes" {
  let x = @tensail.tensor([16777216, 16777218], [2], requires_grad=true)
  assert_eq(x.variance().item(), 1)
  assert_eq(x.variance(correction=1).item(), 2)
  assert_eq(x.std().backward().get(x).to_array(), [-0.5, 0.5])
  let flat = @tensail.ones([3], requires_grad=true)
  assert_eq(flat.std().backward().get(flat).to_array(), [0, 0, 0])
  let huge = @tensail.tensor(
    [3.0e200, 4.0e200],
    [2],
    dtype=F64,
    requires_grad=true,
  )
  assert_close(huge.l2_norm(), [5.0e200], rtol=1.0e-14)
  assert_close(huge.l2_norm().backward().get(huge), [0.6, 0.8])
  let small = @tensail.tensor([3.0e-200, 4.0e-200], [2], dtype=F64)
  assert_close(small.l2_norm(), [5.0e-200], atol=0.0, rtol=1.0e-14)
  let data = [0.2, 0.5, 0.6, 2.1, 1.7, 1.2]
  gradcheck(data, [2, 3], t => t.variance(axis=1, correction=1))
  gradcheck(data, [2, 3], t => t.std(axis=-1, keepdim=true))
  gradcheck(data, [2, 3], t => t.l2_norm())
}

///|
test "norm and finiteness handle tiny values, nonzero offsets and tails" {
  let tiny = @tensail.tensor(
    [3.0e-310, 4.0e-310],
    [2],
    dtype=F64,
    requires_grad=true,
  )
  assert_close(
    tiny.l2_norm().backward().get(tiny),
    [0.6, 0.8],
    atol=1.0e-12,
    rtol=1.0e-12,
  )
  let x = @tensail.tensor(
    [@double.infinity, 3, 0, 0, 0, 4, 0, @double.not_a_number],
    [8],
  )
  let row = x.narrow(0, 1, 6)
  assert_eq(row.norm_value(), 5)
  assert_eq(row.flip(0).norm_value(), 5)
  assert_true(row.all_finite())
  assert_false(x.narrow(0, 0, 3).all_finite())
  assert_false(x.narrow(0, 1, 7).all_finite())
  let huge = @tensail.tensor([3.0e30, 4.0e30], [2])
  assert_close(huge.l2_norm(), [5.0e30])
}
