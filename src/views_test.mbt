///|
test "a chain of strided views and its gradient" {
  let x = @tensail.tensor(
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
    [3, 4],
    requires_grad=true,
  )
  let view = x.slice(1, 1, 4, step=2).t().flip(-1)
  assert_true(view.shares_storage(x))
  assert_eq(view.shape(), [2, 3])
  assert_eq(view.strides(), [2, -4])
  assert_eq(view.to_array(), [9, 5, 1, 11, 7, 3])
  assert_eq(view.at([1, -2]), 7)
  assert_false(view.is_contiguous())
  assert_true(failure(() => view.view([-1])) is @tensail.ShapeError(_))
  let packed = view.flatten()
  assert_false(packed.shares_storage(x))
  assert_eq(packed.to_array(), view.to_array())
  let seed = @tensail.tensor([1, 2, 3, 4, 5, 6], [6])
  assert_eq(packed.backward(seed~).get(x).to_array(), [
    0, 3, 0, 6, 0, 2, 0, 5, 0, 1, 0, 4,
  ])
}

///|
test "a regular stepped slice can be reshaped without a copy" {
  let x = @tensail.tensor([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], [3, 4])
  let y = x.slice(1, 0, 4, step=2).view([2, -1])
  assert_true(y.shares_storage(x))
  assert_eq(y.strides(), [6, 2])
  assert_eq(y.to_array(), [0, 2, 4, 6, 8, 10])
  let reverse = x.flatten().flip(0).view([2, 3, 2])
  assert_eq(reverse.strides(), [-6, -2, -1])
  assert_eq(reverse.at([1, 0, 0]), 5)
  let row = x.narrow(0, 1, 1).squeeze().unsqueeze(-1)
  assert_true(row.is_contiguous())
  assert_true(row.contiguous().shares_storage(x))
  assert_eq(row.flatten().to_array(), [4, 5, 6, 7])
}

///|
test "permutation, singleton insertion and selection preserve gradients" {
  let x = @tensail.tensor(
    [1, 2, 3, 4, 5, 6, 7, 8],
    [2, 2, 2],
    requires_grad=true,
  )
  let p = x.permute([2, 0, -2]).unsqueeze(2)
  assert_eq(p.shape(), [2, 2, 1, 2])
  assert_eq(p.to_array(), [1, 3, 5, 7, 2, 4, 6, 8])
  let y = p.squeeze(axis=2).select(-1, -1)
  assert_eq(y.to_array(), [3, 7, 4, 8])
  let g = y.backward(seed=@tensail.tensor([1, 2, 3, 4], [2, 2]))
  assert_eq(g.get(x).to_array(), [0, 0, 1, 3, 0, 0, 2, 4])
  assert_true(failure(() => x.permute([0, -3, 2])) is @tensail.ShapeError(_))
  assert_true(failure(() => x.reshape([2, -1, -1])) is @tensail.ShapeError(_))
  assert_true(failure(() => x.slice(1, 0, 3)) is @tensail.IndexError(_))
  assert_true(failure(() => x.squeeze(axis=0)) is @tensail.ShapeError(_))
}

///|
test "empty and scalar view semantics" {
  let x = @tensail.zeros([0, 3])
  assert_eq(x.reshape([-1, 2]).shape(), [0, 2])
  assert_true(failure(() => x.reshape([-1, 0])) is @tensail.ShapeError(_))
  assert_eq(x.t().slice(-1, 0, 0).to_array(), [])
  assert_eq(@tensail.scalar(2).flatten().squeeze().shape(), [])
  let s = @tensail.scalar(1, requires_grad=true)
  let expanded = s.broadcast_to([3, 0, 2])
  assert_eq(expanded.sum().backward().get(s).item(), 0)
  assert_true(failure(() => x.broadcast_to([1, 3])) is @tensail.ShapeError(_))
}

///|
test "broadcast rows reuse their origin only when the entire outer prefix repeats" {
  for dtype in [@tensail.F32, F64] {
    let x = @tensail.arange(24, dtype~).reshape([2, 3, 4])
    let row = @tensail.arange(8, dtype~).narrow(0, 2, 4).flip(0)
    let batch = @tensail.arange(8, dtype~).reshape([2, 1, 4]).flip(0)
    let col = @tensail.arange(3, dtype~).reshape([1, 3, 1])
    let expected = Array::makei(24, i => {
      let v = 5 - i % 4 + (1 - i / 12) * 4 + i % 4 - i - i / 4 % 3
      v.to_double()
    })
    assert_eq(row.add(batch).sub(x).sub(col).to_array(), expected)
    assert_eq(batch.add(row).sub(col).sub(x).to_array(), expected)
    assert_eq(x.add(row).select(0, 1).select(0, 2).to_array(), [25, 25, 25, 25])
  }
}
