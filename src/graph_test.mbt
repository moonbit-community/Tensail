///|
test "a plan is a snapshot with shared outputs and eager gradients" {
  let g = @tensail.Graph()
  let shape = [2, 3]
  let x = g.input(shape)
  let shifted = x.shift(1)
  let w = g.input([2, 3])
  let b = g.input([2])
  let y = shifted.linear(w, bias=b).silu()
  let loss = y.mul(y).add(y).mean()
  let plan = g.compile([loss, y, x, y])
  ignore(g.input([5]))
  shape[0] = 3
  x.shape()[0] = 7
  plan.input_shapes()[0][0] = 8
  plan.output_shapes()[1][1] = 9
  assert_eq(plan.input_shapes(), [[2, 3], [2, 3], [2]])
  assert_eq(plan.output_shapes(), [[], [2, 2], [2, 3], [2, 2]])
  for dtype in [@tensail.F32, F64] {
    let a = padded_matrix(2, 3, dtype).flip(1).track()
    let weight = padded_matrix(3, 2, dtype).t().track()
    let bias = @tensail.tensor([0.5, -0.2], [2], dtype~, requires_grad=true)
    let args = [a, weight, bias]
    let out = plan.run(args)
    let expected = a.shift(1).linear(weight, bias~).silu()
    let reference = expected.square().add(expected).mean()
    assert_true(out[2].shares_storage(a))
    assert_true(out[1].shares_storage(out[3]))
    assert_close(out[1], expected.to_array())
    assert_close(out[0], reference.to_array())
    let grads = out[0].backward()
    let want = reference.backward()
    for input in args {
      assert_close(grads.get(input), want.get(input).to_array())
    }
    let again = plan.run([a.neg(), weight, bias])
    assert_close(
      again[1],
      a.neg().shift(1).linear(weight, bias~).silu().to_array(),
    )
    assert_close(out[1], expected.to_array())
  }
}

///|
test "plan boundaries validate ownership, dimensions and dtypes" {
  let g = @tensail.Graph()
  let x = g.input([2, 3])
  let b = g.input([3])
  let other = @tensail.Graph().input([3])
  assert_true(failure(() => x.add(other)) is @tensail.InvalidArgument(_))
  assert_true(failure(() => g.compile([other])) is @tensail.InvalidArgument(_))
  assert_true(failure(() => g.compile([])) is @tensail.InvalidArgument(_))
  assert_true(failure(() => x.matmul(x)) is @tensail.ShapeError(_))
  assert_true(
    failure(() => b.matmul(x, transpose_a=true)) is @tensail.ShapeError(_),
  )
  assert_true(failure(() => x.linear(x, bias=b)) is @tensail.ShapeError(_))
  assert_true(failure(() => x.mean(axis=2)) is @tensail.AxisError(2, 2))
  assert_true(failure(() => g.input([65536, 65536])) is @tensail.ShapeError(_))
  let plan = g.compile([x.add(b)])
  let a = @tensail.ones([2, 3])
  let v = @tensail.ones([3])
  assert_true(failure(() => plan.run([a])) is @tensail.InvalidArgument(_))
  assert_true(failure(() => plan.run([a, a])) is @tensail.ShapeError(_))
  assert_true(
    failure(() => plan.run([a, v.cast(F64)])) is @tensail.DTypeError(_),
  )
}

///|
test "graph matrix dimensions include vectors and independent batch broadcasts" {
  for
    pair in [
      ([3], [3]),
      ([3], [2, 3, 4]),
      ([4, 3], [3]),
      ([2, 1, 3, 4], [1, 7, 4, 5]),
      ([1, 0, 3], [3, 2]),
      ([2, 0], [0, 3]),
    ] {
    let (a, b) = pair
    let g = @tensail.Graph()
    let out = g.input(a).matmul(g.input(b))
    let left = @tensail.ones(a)
    let right = @tensail.ones(b)
    let result = g.compile([out]).run([left, right])[0]
    assert_eq(out.shape(), result.shape())
    assert_eq(result.to_array(), left.matmul(right).to_array())
  }
}

///|
test "plan compilation and evaluation are iterative" {
  let graph = @tensail.Graph()
  let input = graph.input([])
  let mut y = input
  for _ in 0..<10000 {
    y = y.shift(1)
  }
  let plan = graph.compile([y, input])
  assert_eq(plan.run([@tensail.scalar(9)])[0].item(), 10009)
}
