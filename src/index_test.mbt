///|
test "gather repeated ids on non-contiguous storage and accumulate VJPs" {
  let input = @tensail.arange(12, requires_grad=true)
  let source = input.reshape([4, 3]).t()
  let data = [1, 1, 0, 2, 3, 0]
  let ids = @tensail.indices(data, [3, 2])
  data[0] = -1
  assert_eq(ids.at([0, 0]), 1)
  let selected = source.gather(1, ids)
  assert_eq(selected.to_array(), [3, 3, 1, 7, 11, 2])
  let seed = @tensail.arange(7, start=1).reshape([3, 2])
  let grad = selected.backward(seed~).get(input)
  assert_eq(grad.to_array(), [0, 3, 6, 3, 0, 0, 0, 4, 0, 0, 0, 5])
  assert_true(
    failure(() => source.gather(1, @tensail.indices([-1], [1, 1])))
    is @tensail.IndexError(_),
  )
  assert_true(
    failure(() => source.gather(1, @tensail.indices([4], [1, 1])))
    is @tensail.IndexError(_),
  )
  assert_true(
    failure(() => source.gather(0, @tensail.indices([0], [1])))
    is @tensail.ShapeError(_),
  )
}

///|
test "scatter_add is functional and both arguments are differentiable" {
  let x = @tensail.arange(6).reshape([2, 3]).track()
  let v = @tensail.arange(4).reshape([2, 2]).track()
  let ids = @tensail.indices([1, 1, 0, 2], [2, 2])
  let out = x.scatter_add(-1, ids, v)
  assert_eq(out.to_array(), [0, 2, 2, 5, 4, 8])
  assert_eq(x.to_array(), [0, 1, 2, 3, 4, 5])
  let seed = @tensail.arange(7, start=1).reshape([2, 3])
  let gradients = out.backward(seed~)
  assert_eq(gradients.get(x).to_array(), seed.to_array())
  assert_eq(gradients.get(v).to_array(), [2, 2, 4, 6])
}

///|
test "embedding appends channels and repeated rows add gradients" {
  let table = @tensail.arange(12).reshape([4, 3]).track()
  let indices = @tensail.indices([2, 1, 2, 3], [2, 2])
  let y = table.embedding(indices)
  assert_eq(y.shape(), [2, 2, 3])
  assert_eq(y.to_array(), [6, 7, 8, 3, 4, 5, 6, 7, 8, 9, 10, 11])
  assert_eq(y.sum().backward().get(table).to_array(), [
    0, 0, 0, 1, 1, 1, 2, 2, 2, 1, 1, 1,
  ])
  assert_eq(table.index_select(-1, [1, 0]).to_array(), [1, 0, 4, 3, 7, 6, 10, 9])
  assert_eq(table.index_select(0, []).shape(), [0, 3])
  let grid = indices.reshape([4, 1]).broadcast_to([4, 2])
  assert_eq(grid.reshape([-1]).to_array(), [2, 2, 1, 1, 2, 2, 3, 3])
  assert_eq(table.gather(0, grid).to_array(), [6, 7, 3, 4, 6, 7, 9, 10])
}

///|
test "masks broadcast and select only the active branch including during backward" {
  let x = @tensail.tensor([1, 2, 3], [1, 3], requires_grad=true)
  let y = @tensail.tensor([7, 8], [2, 1], requires_grad=true)
  let mask = @tensail.mask([true, false, false, true, true, false], [2, 3])
  let z = mask.choose(x, y)
  assert_eq(z.to_array(), [1, 7, 7, 1, 2, 8])
  let seed = @tensail.arange(7, start=1).reshape([2, 3])
  let grads = z.backward(seed~)
  assert_eq(grads.get(x).to_array(), [5, 5, 0])
  assert_eq(grads.get(y).to_array(), [5, 6])
  let nan = @tensail.scalar(-1).sqrt()
  assert_true(mask.choose(x, nan).is_finite().to_array() == mask.to_array())
  assert_true(mask.choose(x, nan).masked_fill(mask.invert(), 0).all_finite())
  let cond = x.lt(@tensail.scalar(3))
  assert_eq(cond.broadcast_to([2, 3]).count(), 4)
  assert_true(cond.logical_or(cond.invert()).all())
  assert_false(cond.logical_and(cond.invert()).any())
  assert_eq(x.eq(x).to_tensor().to_array(), [1, 1, 1])
  assert_true(x.ne(y).all())
  assert_true(@tensail.mask([false], [1]).broadcast_to([0]).all())
  assert_false(@tensail.mask([true], [1]).broadcast_to([0]).any())
}
