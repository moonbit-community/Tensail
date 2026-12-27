///|
fn[T] failure(
  f : () -> T raise @tensail.TensorError,
) -> @tensail.TensorError raise {
  ignore(f()) catch {
    err => return err
  }
  fail("expected a tensor error")
}

///|
test "storage precision and read-only boundaries" {
  let data = [1.0, 2.0, 3.0, 16777217.0]
  let shape = [2, 2]
  let x = @tensail.tensor(data, shape)
  let y = @tensail.tensor(data, shape, dtype=F64, requires_grad=true)
  data[0] = 99.0
  shape[1] = 1
  x.shape()[0] = 0
  x.strides()[0] = 100
  y.to_array()[0] = 7.0
  assert_eq(x.shape(), [2, 2])
  assert_eq(x.strides(), [2, 1])
  assert_eq(x.size(-1), 2)
  assert_eq(x.at([0, 0]), 1.0)
  assert_eq(x.at([-1, -1]), 16777216.0)
  assert_eq(y.at([1, 1]), 16777217.0)
  assert_eq(y.at([0, 0]), 1.0)
  assert_true(y.requires_grad())
  assert_false(y.detach().requires_grad())
  assert_true(y.shares_storage(y.detach()))
  assert_false(x.shares_storage(y))
  assert_eq(@tensail.from_floats(x.to_floats(), [4]).dtype(), F32)
}

///|
test "scalars, empty dimensions, typed input errors" {
  let s = @tensail.scalar(3.0)
  assert_eq(s.rank(), 0)
  assert_eq(s.numel(), 1)
  assert_eq(s.at([]), 3.0)
  assert_eq(s.item(), 3.0)
  let x = @tensail.zeros([5, 0, 4])
  assert_eq(x.numel(), 0)
  assert_true(x.is_contiguous())
  assert_eq(x.to_array(), [])
  assert_true(failure(() => x.item()) is @tensail.ShapeError(_))
  assert_true(failure(() => x.at([0, 0, 0])) is @tensail.IndexError(_))
  assert_true(failure(() => x.size(-4)) is @tensail.AxisError(-4, 3))
  assert_true(failure(() => @tensail.tensor([], [])) is @tensail.ShapeError(_))
  assert_true(failure(() => @tensail.ones([-1, 2])) is @tensail.ShapeError(_))
  assert_true(
    failure(() => @tensail.zeros([65536, 65536])) is @tensail.ShapeError(_),
  )
}
