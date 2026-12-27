///|
/// PyTorch Float64 reference values with partial pivoting and two RHS batches.
test "a shared LU handles multiple pivot swaps, broadcast right sides and both adjoints" {
  for dtype in [@tensail.F32, F64] {
    let a = @tensail.tensor(
      [0, 3, 1, 1, 0, 2, 4, 1, -1],
      [3, 3],
      dtype~,
      requires_grad=true,
    )
    let b = @tensail.arange(13, start=1, dtype~).reshape([2, 3, 2]).track()
    let x = a.solve(b)
    let tol = if dtype == F64 { 1.0e-12 } else { 1.0e-5 }
    assert_eq(x.shape(), b.shape())
    assert_close(a.matmul(x), b.to_array(), atol=tol, rtol=tol)
    assert_close(a.det(), [28], atol=tol, rtol=tol)
    let seed = @tensail.arange(12, dtype~).shift(-5).reshape(x.shape())
    let g = x.backward(seed~)
    assert_close(
      g.get(a),
      [
        -6.489795918367346, -3.4387755102040813, -6.683673469387753, -12.16326530612245,
        -5.979591836734694, -12.061224489795917, 4.040816326530613, 0.7448979591836735,
        2.7653061224489797,
      ],
      atol=tol,
      rtol=tol,
    )
    assert_close(
      g.get(b),
      [
        -0.6428571428571428, -0.35714285714285715, -0.7142857142857143, -0.28571428571428575,
        -1.0714285714285714, -0.9285714285714286, 1.0714285714285714, 1.357142857142857,
        1.857142857142857, 2.285714285714286, -0.21428571428571425, -0.07142857142857151,
      ],
      atol=tol,
      rtol=tol,
    )
    assert_eq(x.backward(seed~).get(a).to_array(), g.get(a).to_array())
    assert_eq(a.to_array(), [0, 3, 1, 1, 0, 2, 4, 1, -1])
    assert_eq(b.to_array(), @tensail.arange(13, start=1, dtype~).to_array())
  }
}

///|
test "batched vector solve, inverse, determinant and triangle gradients" {
  let data = [3.0, 1.0, 2.0, 4.0, 1.0, 2.0, 4.0, -1.0]
  let a = @tensail.tensor(data, [2, 2, 2], dtype=F64)
  let b = @tensail.tensor([2.0, -1.0], [2], dtype=F64)
  let x = a.solve(b)
  assert_eq(x.shape(), [2, 2])
  assert_close(a.matmul(x.unsqueeze(-1)), [2, -1, 2, -1])
  assert_close(
    a.t().inverse().matmul(a.t()),
    [1, 0, 0, 1, 1, 0, 0, 1],
    atol=1.0e-12,
  )
  let (sign, logabs) = a.slogdet()
  assert_eq(sign.to_array(), [1, -1])
  assert_close(logabs.exp(), [10, 9])
  gradcheck(data, [2, 2, 2], a => a.t().inverse())
  gradcheck(data, [2, 2, 2], a => a.solve(b))
  gradcheck(data, [2, 2, 2], a => a.det())
  gradcheck(data, [2, 2, 2], a => a.slogdet().1)
  gradcheck([2.0, -1.0], [2], b => a.solve(b))
  gradcheck(data, [2, 2, 2], a => a.solve_triangular(b))
  gradcheck(data, [2, 2, 2], a => {
    a.solve_triangular(b, upper=true, unit_diagonal=true)
  })
  gradcheck([2.0, -1.0], [2], b => a.solve_triangular(b, upper=true))
  let lower = @tensail.tensor([0, 3, -1, 0], [2, 2], dtype=F64)
  assert_close(lower.solve_triangular(b, unit_diagonal=true), [2, 1])
}

///|
test "Cholesky gradients are symmetric and reconstruct the input" {
  let a = @tensail.tensor(
    [4, 12, -16, 12, 37, -43, -16, -43, 98],
    [3, 3],
    requires_grad=true,
  )
  let l = a.cholesky()
  assert_close(l, [2, 0, 0, 6, 1, 0, -8, 5, 3])
  assert_close(l.matmul(l.t()), a.to_array())
  assert_eq(a.cholesky(upper=true).to_array(), l.t().to_array())
  let g = l.sum().backward().get(a)
  assert_close(g, g.t().to_array(), atol=1.0e-5)
  let data = [0.5, 1.0, 1.2, 0.3, 0.9, 0.8, 1.4, -0.3]
  let eye = @tensail.eye(2, dtype=F64)
  gradcheck(data, [2, 2, 2], x => x.matmul(x.t()).add(eye).cholesky())
  gradcheck(data, [2, 2, 2], x => x.t().matmul(x).add(eye).cholesky(upper=true))
}

///|
test "empty, singular, malformed and nonfinite systems" {
  let empty = @tensail.zeros([2, 0, 0])
  assert_eq(empty.inverse().shape(), empty.shape())
  assert_eq(empty.det().to_array(), [1, 1])
  assert_eq(empty.cholesky().shape(), empty.shape())
  let singular = @tensail.tensor([1, 2, 2, 4], [2, 2], requires_grad=true)
  let (sign, logabs) = singular.slogdet()
  assert_eq(sign.item(), 0)
  assert_true(logabs.item().is_neg_inf())
  assert_eq(singular.det().item(), 0)
  assert_true(failure(() => logabs.backward()) is @tensail.GradientError(_))
  assert_true(
    failure(() => singular.inverse()) is @tensail.LinearAlgebraError(_),
  )
  let bad = @tensail.tensor([1, 2, 2, 1], [2, 2])
  assert_true(failure(() => bad.cholesky()) is @tensail.LinearAlgebraError(_))
  assert_true(
    failure(() => bad.triu().cholesky()) is @tensail.LinearAlgebraError(_),
  )
  assert_true(
    failure(() => bad.solve(@tensail.zeros([3]))) is @tensail.ShapeError(_),
  )
  assert_true(
    failure(() => @tensail.full([2, 2], @double.infinity).inverse())
    is @tensail.LinearAlgebraError(_),
  )
  let zeros = @tensail.zeros([2, 2])
  assert_true(
    failure(() => zeros.solve_triangular(zeros))
    is @tensail.LinearAlgebraError(_),
  )
  assert_true(
    failure(() => @tensail.zeros([3, 2]).inverse()) is @tensail.ShapeError(_),
  )
  assert_eq(@tensail.eye(3).solve(@tensail.zeros([3, 0])).shape(), [3, 0])
}

///|
test "padded non-contiguous systems broadcast over disjoint batch dimensions" {
  let rng = @tensail.generator(9572UL)
  let a = @tensail.randn([2, 1, 9, 11], rng~, dtype=F64).narrow(-1, 1, 9)
  let b = @tensail.randn([1, 3, 4, 9], rng~, dtype=F64).t().track()
  let spd = a.matmul(a.t()).add(@tensail.eye(9, dtype=F64)).track()
  let x = spd.solve(b)
  assert_eq(x.shape(), [2, 3, 9, 4])
  assert_close(
    spd.matmul(x),
    b.broadcast_to(x.shape()).to_array(),
    atol=1.0e-12,
    rtol=1.0e-12,
  )
  let l = spd.cholesky()
  let by_cholesky = l.t().solve_triangular(l.solve_triangular(b), upper=true)
  assert_close(by_cholesky, x.to_array(), atol=1.0e-12, rtol=1.0e-12)
  let grads = x.sum().backward()
  assert_eq(grads.get(spd).shape(), spd.shape())
  assert_eq(grads.get(b).shape(), b.shape())
}
