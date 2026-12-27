///|
test "matmul promotes and restores vector axes, including dot gradients" {
  let a = @tensail.tensor([1, 2, 3], [3], requires_grad=true)
  let b = @tensail.tensor([4, 5, 6], [3], requires_grad=true)
  let dot = a.matmul(b)
  assert_eq(dot.shape(), [])
  assert_eq(dot.item(), 32)
  let grads = dot.backward()
  assert_eq(grads.get(a).to_array(), b.to_array())
  assert_eq(grads.get(b).to_array(), a.to_array())
  let m = @tensail.tensor([1, 2, 3, 4, 5, 6], [2, 3], requires_grad=true)
  assert_eq(m.matmul(a).to_array(), [14, 32])
  let left = a.matmul(m.t())
  assert_eq(left.shape(), [2])
  assert_eq(left.to_array(), [14, 32])
  let g = left.sum().backward()
  assert_eq(g.get(a).to_array(), [5, 7, 9])
  assert_eq(g.get(m).to_array(), [1, 2, 3, 1, 2, 3])
  assert_true(failure(() => m.matmul(m)) is @tensail.ShapeError(_))
  assert_true(
    failure(() => a.matmul(@tensail.scalar(1))) is @tensail.ShapeError(_),
  )
}

///|
test "independent batch broadcasts and non-contiguous gradients" {
  let a = @tensail.tensor(
    [1, 2, 3, 4],
    [2, 1, 1, 2],
    dtype=F64,
    requires_grad=true,
  )
  let b = @tensail.tensor(
    [1, 0, 0, 1, 2, 3],
    [1, 3, 2, 1],
    dtype=F64,
    requires_grad=true,
  )
  let y = a.matmul(b)
  assert_eq(y.shape(), [2, 3, 1, 1])
  assert_eq(y.to_array(), [1, 2, 8, 3, 4, 18])
  let seed = @tensail.tensor([1, 4, 2, 5, 3, 6], [3, 2, 1, 1], dtype=F64).transpose(
    0, 1,
  )
  let grads = y.backward(seed~)
  assert_eq(grads.get(a).shape(), a.shape())
  assert_eq(grads.get(b).shape(), b.shape())
  assert_eq(grads.get(a).to_array(), [7, 11, 16, 23])
  assert_eq(grads.get(b).to_array(), [13, 18, 17, 24, 21, 30])
}

///|
test "empty output, zero inner dimension and empty gradients" {
  let a = @tensail.zeros([2, 0], requires_grad=true)
  let b = @tensail.zeros([0, 3], requires_grad=true)
  let y = a.matmul(b)
  assert_eq(y.shape(), [2, 3])
  assert_eq(y.to_array(), [0, 0, 0, 0, 0, 0])
  let g = y.sum().backward()
  assert_eq(g.get(a).shape(), [2, 0])
  assert_eq(g.get(b).shape(), [0, 3])
  let empty = @tensail.zeros([0, 2, 3]).matmul(@tensail.ones([3, 5]))
  assert_eq(empty.shape(), [0, 2, 5])
  assert_eq(@tensail.zeros([0]).matmul(@tensail.zeros([0])).item(), 0)
}

///|
test "linear weight convention, bias, flattened batches and VJPs" {
  let x = @tensail.tensor([1, 2, 3, 4, 5, 6], [2, 1, 3], requires_grad=true)
  let w = @tensail.tensor([1, 0, -1, 0, 2, 1], [2, 3], requires_grad=true)
  let b = @tensail.tensor([3, -2], [2], requires_grad=true)
  let y = x.linear(w, bias=b)
  assert_eq(y.shape(), [2, 1, 2])
  assert_eq(y.to_array(), [1, 5, 1, 14])
  let seed = @tensail.tensor([1, 2, 3, 4], [2, 1, 2])
  let g = y.backward(seed~)
  assert_eq(g.get(x).to_array(), [1, 4, 1, 3, 8, 1])
  assert_eq(g.get(w).to_array(), [13, 17, 21, 18, 24, 30])
  assert_eq(g.get(b).to_array(), [4, 6])
  let equivalent = x.matmul(w.t()).add(b)
  let reference = equivalent.backward(seed~)
  for t in [x, w, b] {
    assert_eq(reference.get(t).to_array(), g.get(t).to_array())
  }
  assert_eq(x.select(0, 1).squeeze().linear(w).shape(), [2])
  assert_true(failure(() => x.linear(w, bias=w)) is @tensail.ShapeError(_))
}

///|
fn padded_matrix(
  rows : Int32,
  cols : Int32,
  dtype : @tensail.DType,
) -> @tensail.Tensor raise {
  let size = (rows + 1) * (cols + 3)
  let data = Array::makei(size, i => (i % 7 - 3).to_double())
  @tensail.tensor(data, [rows + 1, cols + 3], dtype~)
  .narrow(0, 1, rows)
  .narrow(1, 1, cols)
}

///|
test "matrix strides, offsets and packing agree with an independent dot product" {
  for dtype in [@tensail.F32, F64] {
    for (m, k, n) in [(1, 1, 1), (1, 4, 3), (3, 2, 5), (5, 33, 1), (4, 35, 7)] {
      let lhs = padded_matrix(m, k, dtype)
      let rhs = padded_matrix(k, n, dtype)
      for
        a in [
          lhs,
          padded_matrix(k, m, dtype).t(),
          lhs.flip(-1),
          lhs.select(0, 0).broadcast_to([m, k]),
        ] {
        for b in [rhs, padded_matrix(n, k, dtype).t(), rhs.flip(0)] {
          let out = a.matmul(b)
          for i in 0..<m {
            for j in 0..<n {
              let mut reference = 0.0
              for p in 0..<k {
                reference += a.at([i, p]) * b.at([p, j])
              }
              assert_eq(out.at([i, j]), reference)
            }
          }
        }
      }
    }
  }
}

///|
/// CI selects a backend explicitly so a silent fallback cannot masquerade
/// as successful Accelerate, OpenBLAS or Metal coverage.
#cfg(target="native")
test "backend dispatch for batched products and adjoints" {
  let before = @tensail.metal_stats()
  let expected = @env.get_env_var("TENSAIL_TEST_BACKEND")
  match expected {
    Some("Accelerate") => assert_eq(@tensail.blas_backend, Accelerate)
    Some("OpenBLAS") => assert_eq(@tensail.blas_backend, OpenBLAS)
    Some("Portable") => {
      assert_eq(@tensail.blas_backend, Portable)
      assert_eq(before, None)
    }
    Some("Metal") => assert_true(before is Some({ min_dim: 1, .. }))
    Some(name) => fail("unknown test backend \{name}")
    None => ()
  }
  let x = padded_matrix(32, 64, F32).t().broadcast_to([2, 64, 32]).track()
  let y = padded_matrix(96, 32, F32).t().track()
  let result = x.matmul(y)
  let gradients = result.sum().backward()
  assert_close(result, x.cast(F64).matmul(y.cast(F64)).to_array())
  assert_close(
    gradients.get(y),
    x.sum_axes([0, 1]).reshape([32, 1]).broadcast_to([32, 96]).to_array(),
  )
  assert_close(
    gradients.get(x),
    y.sum(axis=1).broadcast_to([2, 64, 32]).to_array(),
  )
  if before is Some(stats) && stats.min_dim == 1 {
    guard @tensail.metal_stats() is Some(after) else {
      fail("Metal was disabled")
    }
    let completed = after.completed - stats.completed
    let fallbacks = after.fallbacks - stats.fallbacks
    assert_eq(completed + fallbacks, 6L)
    if expected == Some("Metal") {
      assert_eq(fallbacks, 0L)
    }
  }
}

///|
test "successive matrix products overwrite scratch and preserve prior outputs" {
  let original = padded_matrix(7, 5, F32)
  let saved = original.matmul(original.t())
  let snapshot = saved.to_array()
  for (m, k, n) in [(7, 5, 7), (7, 5, 7), (5, 7, 3), (7, 5, 7)] {
    let a = padded_matrix(m, k, F32)
    let b = padded_matrix(n, k, F32).t()
    let poison = a.scale(@double.not_a_number).matmul(b)
    assert_false(poison.all_finite())
    let empty = @tensail.zeros([m, k]).matmul(b)
    assert_eq(empty.norm_value(), 0)
    let left = a.shift(1)
    let right = b.scale(2)
    let actual = left.matmul(right)
    let want = left.cast(F64).matmul(right.cast(F64))
    assert_eq(actual.to_array(), want.to_array())
    assert_eq(saved.to_array(), snapshot)
  }
}

///|
test "partial products stay on host even with a forced eager Metal threshold" {
  guard @tensail.metal_stats() is Some(before) else { return }
  for (m, n, k) in [(32, 35, 64), (48, 48, 48), (127, 128, 128), (64, 64, 31)] {
    let y = @tensail.ones([m, k]).matmul(@tensail.ones([k, n]))
    assert_eq(y.at([m - 1, n - 1]), k.to_double())
  }
  let after = @tensail.metal_stats().unwrap()
  assert_eq(after.completed, before.completed)
  assert_eq(after.fallbacks, before.fallbacks)
}
