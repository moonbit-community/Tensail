///|
test "extrema propagate ties, first indices, strided axes and NaNs" {
  let x = @tensail.tensor([2, 4, 4, 3, 0, 1], [2, 3], requires_grad=true)
  let y = x.max(axis=1)
  assert_eq(y.to_array(), [4, 3])
  assert_eq(x.argmax(axis=-1).to_array(), [1, 0])
  assert_eq(x.t().argmin(axis=0).to_array(), [0, 1])
  assert_eq(x.t().argmax().at([]), 2)
  assert_eq(x.min_axes([0, -1]).item(), 0)
  assert_eq(y.sum().backward().get(x).to_array(), [0, 0.5, 0.5, 1, 0, 0])
  let a = @tensail.tensor([4, 1, 4], [3], requires_grad=true)
  let g = x.minimum(a).sum().backward()
  assert_eq(g.get(x).to_array(), [1, 0, 0.5, 1, 1, 1])
  assert_eq(g.get(a).to_array(), [0, 1, 0.5])
  assert_eq(x.maximum(a).to_array(), [4, 4, 4, 4, 1, 4])
  let nan = @tensail.tensor([0, -1, 4], [3]).sqrt()
  assert_eq(nan.argmin().at([]), 1)
  assert_true(nan.max().item().is_nan())
  assert_true(
    failure(() => @tensail.zeros([2, 0]).max(axis=1)) is @tensail.ShapeError(_),
  )
}

///|
test "log probabilities remain finite across underflow and large offsets" {
  let x = @tensail.tensor(
    [1000, -1000, 0, 1.0e10, 1.0e10, 1.0e10],
    [2, 3],
    requires_grad=true,
  )
  let lp = x.log_softmax()
  assert_true(lp.all_finite())
  assert_close(lp, [
    0, -2000, -1000, -1.09861228867, -1.09861228867, -1.09861228867,
  ])
  assert_close(x.softmax().sum(axis=-1), [1, 1])
  assert_close(x.t().log_softmax(axis=0).t(), lp.to_array())
  let weights = @tensail.tensor([1, 2, 3, 4, 5, 6], [2, 3])
  let grad = lp.backward(seed=weights).get(x)
  assert_close(grad, [-5, 2, 3, -1, 0, 1], atol=2.0e-6)
  assert_close(
    x.logsumexp(axis=1).sum().backward().get(x),
    x.softmax().to_array(),
  )
  let e = @tensail.zeros([2, 0])
  assert_eq(e.softmax().shape(), [2, 0])
  assert_true(e.logsumexp().item().is_neg_inf())
  let neg_inf = @tensail.zeros([3]).log()
  assert_true(neg_inf.logsumexp().item().is_neg_inf())
  assert_true(neg_inf.softmax().to_array().all(v => v.is_nan()))
  assert_eq(@tensail.scalar(1).softmax().item(), 1)
}

///|
test "VJPs of normalizers and extrema agree with numerical gradients" {
  let data = [-0.5, -0.1, 0.2, 0.8, 1.0, 1.2]
  gradcheck(data, [2, 3], x => x.softmax())
  gradcheck(data, [2, 3], x => x.t().log_softmax(axis=0))
  gradcheck(data, [2, 3], x => x.logsumexp(axis=0))
  gradcheck(data, [2, 3], x => x.logsumexp())
  gradcheck(data, [2, 3], x => x.max(axis=1))
  gradcheck(data, [2, 3], x => x.minimum(x.flip(0)).min(axis=-1))
}

///|
test "row normalizers match strided reductions and leave input snapshots untouched" {
  for dtype in [@tensail.F32, F64] {
    for width in [1, 2, 3, 4, 5, 8, 17, 129] {
      let x = @tensail.generate(
          [4, width],
          i => (i * 37 % 137 - 65).to_double() * 0.3,
          dtype~,
        )
        .narrow(0, 1, 3)
        .track()
      let saved = x.to_array()
      let y = x.flip(1)
      let s = @tensail.causal_mask(3, width, diagonal=-1)
      let expected = y.softmax().flip(1)
      let logp = y.log_softmax().flip(1)
      assert_close(x.softmax(), expected.to_array())
      assert_close(x.log_softmax(), logp.to_array())
      let masked = x.masked_softmax(s)
      assert_eq(masked.select(0, 0).norm_value(), 0)
      assert_close(masked.sum(axis=1), [0, 1, 1])
      assert_close(x.softmax().sum(axis=1), [1, 1, 1])
      assert_true(masked.square().sum().backward().get(x).all_finite())
      assert_eq(x.to_array(), saved)
    }
  }
  let x = @tensail.tensor([1, 2, @double.not_a_number, 1, 1, 1], [2, 3])
  assert_true(x.softmax().select(0, 0).to_array().all(x => x.is_nan()))
  assert_close(x.softmax().select(0, 1), [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0])
}
