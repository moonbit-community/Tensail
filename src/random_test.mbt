///|
test "keyed uniform and normal draws survive fusion, inlining and independent replays" {
  let g = @tensail.Graph()
  let shape = [7, 37]
  let u = g.rand(shape)
  let z = g.randn(shape, mean=0.5, std=1.25)
  let part = g.compile([u, z, u.mul(z).shift(-0.5).relu()])
  let builder = @tensail.Graph()
  let a = builder.apply(part, [])
  let b = builder.apply(part, [])
  let plan = builder.compile(a + b)
  assert_true(failure(() => plan.run([])) is @tensail.InvalidArgument(_))
  let key = @tensail.RandomKey(0UL)
  let first = plan.run([], key~)
  let words = [0x6627e8d5U, 0xe169c58dU, 0xbc57ac4cU, 0x9b00dbd8U]
  assert_eq(
    first[0].to_array()[:4].to_owned(),
    words.map(w => (w >> 8).to_double() / 16777216.0),
  )
  assert_true(first[0].to_array() != first[3].to_array())
  assert_true(
    first[0].to_array() != plan.run([], key=key.advance())[0].to_array(),
  )
  guard @tensail.metal_metrics() is Some(_) else { return }
  for fuse in [true, false] {
    let gpu = plan.metal(fuse~)
    assert_true(failure(() => gpu.submit([])) is @tensail.InvalidArgument(_))
    let k = @tensail.RandomKey(
      0xfefefefe12345678UL,
      counter=0x1234567887654321UL,
    )
    let first_job = gpu.submit([], key~)
    let next_job = gpu.submit([], key=k)
    for
      (got, want) in [
        (next_job.wait(), plan.run([], key=k)),
        (first_job.wait(), first),
      ] {
      for i, x in got {
        if i % 3 == 0 {
          assert_eq(x.download().to_array(), want[i].to_array())
        } else {
          assert_close(x.download(), want[i].to_array(), atol=2.0e-6)
        }
      }
    }
  }
}

///|
test "dropout reuses masks in tracked replay, symbolic gradients, row tails and split reductions" {
  let shape = [3, 4101]
  let x = @tensail.ones(shape).track()
  let key = @tensail.RandomKey(0xdeadbeef11111111UL, counter=0xffffffffUL)
  let plan = @tensail.capture([x], xs => {
    let masked = xs[0].dropout(0.25)
    [
      masked.sum(),
      masked,
      xs[0].softmax().dropout(0.25),
      xs[0].dropout(0.25).sum(axis=-1),
      @tensail.rand(shape).dropout(0.5).relu(),
      @tensail.randn([3]).shift(2),
    ]
  }).with_gradients([0])
  let host = plan.run([x], key~)
  assert_eq(host[1].to_array(), host[6].to_array())
  assert_eq(host[0].backward().get(x).to_array(), host[1].to_array())
  assert_true(host[1].to_array().contains(0))
  assert_true((host[1].mean().item() - 1.0).abs() < 0.025)
  let again = plan.run([x], key=key.advance())
  assert_true(host[1].to_array() != again[1].to_array())
  assert_true(plan.metal_summary().steps < plan.metal_summary(fuse=false).steps)
  guard @tensail.metal_metrics() is Some(_) else { return }
  let input = x.detach().to_metal()
  for fuse in [false, true] {
    let gpu = plan.metal(fuse~)
    let before = @tensail.metal_metrics().unwrap()
    let out = gpu.run([input], key~)
    let after = @tensail.metal_metrics().unwrap()
    assert_eq(after.uploaded_bytes - before.uploaded_bytes, 16L)
    assert_eq(after.steps - before.steps, gpu.summary().steps.to_int64())
    for i, t in out {
      assert_close(t.download(), host[i].to_array(), atol=2.0e-6)
    }
    assert_eq(out[1].download().to_array(), out[6].download().to_array())
    assert_eq(
      gpu.run([input], key=key.advance())[1].download().to_array(),
      again[1].to_array(),
    )
  }
}

///|
test "capture never advances PCG and identity dropout needs no key" {
  let x = @tensail.ones([100])
  let rng = @tensail.generator(71UL)
  let plain = @tensail.capture([x], xs => [xs[0].dropout(0.0)])
  assert_eq(plain.run([x])[0].to_array(), x.to_array())
  ignore(@tensail.capture([x], xs => [xs[0].dropout(0.3, rng~)]))
  assert_true(
    failure(() => @tensail.capture([], _ => [@tensail.rand([5], rng~)]))
    is @tensail.CaptureError(_),
  )
  assert_true(
    failure(() => {
      @tensail.capture([x], xs => {
        ignore(xs[0].multinomial(2, rng~))
        [xs[0]]
      })
    })
    is @tensail.CaptureError(_),
  )
  assert_eq(
    @tensail.rand([7], rng~).to_array(),
    @tensail.rand([7], rng=@tensail.generator(71UL)).to_array(),
  )
  assert_true(failure(() => x.dropout(1.0)) is @tensail.InvalidArgument(_))
  let g = @tensail.Graph()
  assert_eq(g.compile([g.rand([0, 1])]).run([])[0].shape(), [0, 1])
}

///|
test "bounded integer samples feed embedding without round trips even after rejection" {
  let key = @tensail.RandomKey(0xfa0135UL, counter=0x10555_ffffUL)
  assert_true(
    failure(() => key.randint([2], 4, low=4)) is @tensail.InvalidArgument(_),
  )
  for
    (low, high) in [
      (-2147483648, 1), // almost half the first attempts must be rejected
      (-2147483648, 2147483647),
      (0, 1),
      (-19, -3),
      (0, 71),
      (3, 32771),
    ] {
    let shape = [19, 211]
    let a = key.randint(shape, high, low~)
    assert_eq(
      key.randint([5], high, low~).to_array(),
      a.to_array()[:5].to_owned(),
    )
    for i in a.to_array() {
      assert_true(i >= low && i < high)
    }
    guard @tensail.metal_metrics() is Some(_) else { continue }
    let b = key.randint_metal(shape, high, low~)
    assert_eq(b.download().to_array(), a.to_array())
  }
  guard @tensail.metal_metrics() is Some(_) else { return }
  let x = @tensail.arange(71 * 5).reshape([71, 5])
  let g = @tensail.Graph()
  let y = g.input(x.shape()).embedding(g.index_input([19, 3]))
  let program = g.compile([y]).metal()
  let data = x.to_metal()
  let before = @tensail.metal_metrics().unwrap()
  let ids = key.randint_metal([19, 3], 71)
  let out = program.run([data], indices=[ids])[0]
  let after = @tensail.metal_metrics().unwrap()
  assert_eq(after.uploaded_bytes - before.uploaded_bytes, 16L)
  assert_eq(after.downloaded_bytes, before.downloaded_bytes)
  assert_eq(
    out.download().to_array(),
    x.embedding(key.randint([19, 3], 71)).to_array(),
  )
  assert_eq(key.randint_metal([0], 3).download().to_array(), [])
}
