///|
test "max pooling chooses the first real maximum and accumulates all windows" {
  for dtype in [@tensail.F32, F64] {
    let x = @tensail.tensor(
      [-9, -8, -7, -6, -1, -1, -5, -4, -3],
      [1, 1, 3, 3],
      dtype~,
      requires_grad=true,
    )
    let y = x.max_pool2d((2, 2), stride=(1, 1))
    assert_eq(y.to_array(), [-1, -1, -1, -1])
    assert_eq(y.sum().backward().get(x).to_array(), [0, 0, 0, 0, 4, 0, 0, 0, 0])
    let single = @tensail.full(
      [1, 1, 1, 1],
      @double.neg_infinity,
      dtype~,
      requires_grad=true,
    )
    let padded = single.max_pool2d((2, 2), stride=(1, 1), padding=(1, 1))
    assert_eq(padded.shape(), [1, 1, 2, 2])
    assert_eq(padded.sum().backward().get(single).item(), 4)
    assert_true(
      failure(() => x.max_pool2d((1, 1), padding=(1, 0)))
      is @tensail.ShapeError(_),
    )
  }
}

///|
test "average pooling distinguishes padding, borders and strided batches" {
  let x = @tensail.tensor([1, 2, 3, 4], [1, 1, 2, 2], requires_grad=true)
  let padded = x.avg_pool2d((2, 2), padding=(1, 1))
  assert_eq(padded.to_array(), [0.25, 0.5, 0.75, 1])
  assert_eq(padded.sum().backward().get(x).to_array(), [0.25, 0.25, 0.25, 0.25])
  let unpadded = x.avg_pool2d((2, 2), padding=(1, 1), count_include_pad=false)
  assert_eq(unpadded.to_array(), x.to_array())
  let data = Array::makei(24, i => (i * 13 % 29).to_double() * 0.1)
  gradcheck(data, [2, 2, 2, 3], x => {
    x.t().max_pool2d((2, 2), stride=(1, 1), padding=(1, 0))
  })
  gradcheck(data, [2, 2, 2, 3], x => {
    x
    .flip(0)
    .avg_pool2d((2, 3), stride=(1, 1), padding=(1, 1), count_include_pad=false)
  })
  let empty = @tensail.zeros([0, 3, 8, 6], requires_grad=true)
  let y = empty.avg_pool2d((3, 3))
  assert_eq(y.shape(), [0, 3, 2, 2])
  assert_eq(y.sum().backward().get(empty).shape(), empty.shape())
}
