///|
test "unfold and fold sum all overlapping patches" {
  let x = @tensail.arange(9).reshape([1, 1, 3, 3]).track()
  let cols = x.unfold2d((2, 2))
  assert_eq(cols.shape(), [1, 4, 4])
  assert_eq(cols.to_array(), [0, 1, 3, 4, 1, 2, 4, 5, 3, 4, 6, 7, 4, 5, 7, 8])
  let rebuilt = cols.fold2d((3, 3), (2, 2))
  assert_eq(rebuilt.to_array(), [0, 2, 2, 6, 16, 10, 6, 14, 8])
  let g = rebuilt.sum().backward().get(x)
  assert_eq(g.to_array(), [1, 2, 1, 2, 4, 2, 1, 2, 1])
  assert_true(x.unfold2d((1, 1)).shares_storage(x))
  assert_true(failure(() => x.unfold2d((4, 3))) is @tensail.ShapeError(_))
  assert_true(
    failure(() => cols.fold2d((2, 2), (2, 2))) is @tensail.ShapeError(_),
  )
}

///|
/// PyTorch 2.16, CPU. Depthwise filters with asymmetric strides and dilation.
test "grouped convolution, transposed convolution and gradients match PyTorch" {
  for dtype in [@tensail.F32, F64] {
    let x = @tensail.arange(24, dtype~).shift(-10).reshape([1, 2, 3, 4]).track()
    let w = @tensail.tensor(
      [1, 0, -1, 2, -1, 2, 3, 0],
      [2, 1, 2, 2],
      dtype~,
      requires_grad=true,
    )
    let b = @tensail.tensor([0.5, -1.5], [2], dtype~, requires_grad=true)
    let y = x.conv2d(
      w,
      bias=b,
      stride=(2, 1),
      padding=(1, 0),
      dilation=(1, 2),
      groups=2,
    )
    assert_eq(y.shape(), [1, 2, 2, 2])
    assert_close(y, [-5.5, -4.5, -3.5, -1.5, 4.5, 7.5, 38.5, 42.5])
    let seed = @tensail.arange(9, start=1, dtype~).reshape(y.shape())
    let grads = y.backward(seed~)
    assert_close(grads.get(x), [
      -1, -2, 2, 4, 3, 4, 0, 0, -3, -4, 6, 8, 15, 18, 0, 0, -7, -8, 14, 16, 21, 24,
      0, 0,
    ])
    assert_close(grads.get(w), [-38, -24, -38, -18, 98, 128, 186, 238])
    assert_close(grads.get(b), [10, 26])
    let back = seed.conv_transpose2d(
      w,
      stride=(2, 1),
      padding=(1, 0),
      dilation=(1, 2),
      output_padding=(1, 0),
      groups=2,
    )
    assert_eq(back.shape(), x.shape())
    assert_eq(back.to_array(), grads.get(x).to_array())
  }
}

///|
test "convolution differentiates multiple batches, strided inputs and shared weights" {
  let data = Array::makei(24, i => (i - 11).to_double() / 10.0)
  let w = @tensail.linspace(-0.3, 0.8, 16, dtype=F64).reshape([2, 2, 2, 2])
  gradcheck(data, [2, 2, 2, 3], x => {
    x.flip(3).conv2d(w, padding=(1, 1), stride=(1, 2))
  })
  let x = @tensail.tensor(data, [2, 2, 2, 3], dtype=F64)
  gradcheck(w.to_array(), w.shape(), k => x.conv2d(k))
  gradcheck(data, [2, 2, 2, 3], x => x.conv_transpose2d(w, stride=(2, 2)))
  let empty = @tensail.zeros([0, 2, 3, 4], dtype=F64)
  assert_eq(empty.conv2d(w).shape(), [0, 2, 2, 3])
  assert_true(failure(() => x.conv2d(w, groups=2)) is @tensail.ShapeError(_))
  assert_true(
    failure(() => x.conv2d(w, stride=(0, 1))) is @tensail.ShapeError(_),
  )
}
