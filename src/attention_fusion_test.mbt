///|
test "short causal attention respects the position of both packing boundaries" {
  let rng = @tensail.generator(99211UL)
  for
    (m, n, d, diag) in [
      (1, 3, 32, 2),
      (5, 17, 64, -1),
      (3, 65, 128, 62),
      (8, 513, 64, 505),
      (1, 2048, 64, 2047),
      (2, 7, 32, -2147483648),
      (2, 9, 128, 2147483647),
    ] {
    let q = @tensail.randn([2, m, d], rng~).scale(0.3)
    let k = @tensail.randn([2, n, d], rng~).scale(0.3)
    let v = @tensail.randn([2, n, d], rng~).scale(0.3)
    let args = [q, k, v]
    let p = @tensail.capture(args, xs => {
      [
        xs[0]
        .scale(0.17231)
        .matmul(xs[1].t())
        .causal_softmax(diagonal=diag)
        .matmul(xs[2]),
      ]
    })
    assert_eq(p.metal_summary().steps, 1)
    for dtype in [@tensail.F32, F16, BF16] {
      fn round(x : @tensail.Tensor) -> @tensail.Tensor {
        x.cast(dtype).cast(F32)
      }
      let prob = round(q.scale(0.17231))
        .matmul(round(k).t())
        .causal_softmax(diagonal=diag)
      let expected = round(prob).matmul(round(v))
      let plan = if dtype == F32 { p } else { p.autocast(dtype) }
      assert_eq(plan.metal_summary().steps, if dtype == F32 { 1 } else { 3 })
      check_plan_outputs(plan, args, [expected])
      if @tensail.metal_compact_available() {
        let packed = plan.metal(compact=[0, 1, 2])
        assert_eq(packed.input_dtypes(), [@tensail.F32, dtype, dtype])
        assert_eq(packed.summary().steps, 1)
        assert_eq(packed.summary().scratch_bytes, 0L)
        let out = packed.run([
          q.to_metal(),
          k.cast(dtype).to_metal(),
          v.cast(dtype).to_metal(),
        ])
        assert_close(out[0].download(), expected.to_array(), atol=1.0e-5)
      }
    }
  }
}

///|
test "fusion rounds probabilities before reading values and preserves shared probabilities" {
  let g = @tensail.Graph()
  let q = g.input([2, 32])
  let k = g.input([3, 32])
  let v = g.input([3, 32])
  let scores = q.matmul(k, transpose_b=true).scale(0.125)
  let prob = scores.softmax()
  let y = prob.matmul(v)
  let args = [
    @tensail.ones(q.shape()),
    @tensail.ones(k.shape()),
    @tensail.ones(v.shape()),
  ]
  let weights = @tensail.full([2, 3], 1.0 / 3.0)
  for dtype in [@tensail.F16, BF16] {
    let plan = g.compile([y]).autocast(dtype)
    let expected = weights.cast(dtype).cast(F32).matmul(args[2])
    assert_true(expected.at([0, 0]) != 1.0)
    assert_eq(plan.metal_summary().steps, 4)
    check_plan_outputs(plan, args, [expected])
    let visible = g.compile([y, prob, scores]).autocast(dtype)
    check_plan_outputs(visible, args, [
      expected,
      weights,
      @tensail.full([2, 3], 4.0),
    ])
    if @tensail.metal_compact_available() {
      let data = args.map(x => x.cast(dtype).to_metal())
      let packed = plan.metal(compact=[0, 1, 2])
      assert_eq(packed.summary().steps, 1)
      assert_close(packed.run(data)[0].download(), expected.to_array())
      let saved = visible.metal(compact=[0, 1, 2])
      let out = saved.run(data)
      assert_close(out[0].download(), expected.to_array())
      assert_close(out[1].download(), weights.to_array())
      assert_close(out[2].download(), Array::make(6, 4.0))
    }
  }
}

///|
test "attention leaves shared query scaling and backward dependencies live" {
  let q = @tensail.generate([4, 32], i => (i % 11 - 5).to_double() / 16.0)
  let k = @tensail.generate([23, 32], i => (i % 19 - 9).to_double() / 32.0)
  let args = [q, k]
  let p = @tensail.capture(args, xs => {
    let left = xs[0].scale(0.375)
    let weights = left.matmul(xs[1].t()).causal_softmax(diagonal=19)
    [weights.matmul(xs[1]), left]
  })
  assert_eq(p.metal_summary().steps, 2)
  for plan in [p, p.autocast(BF16)] {
    let loss = plan.with_gradients([0, 1], seed=true)
    let seeded = [q, k, @tensail.ones(q.shape())]
    check_plan_outputs(plan, args, plan.run(args, fuse=false))
    check_plan_outputs(loss, seeded, loss.run(seeded, fuse=false))
  }
}

///|
test "short attention preserves the unfused order before probability rounding" {
  guard @tensail.metal_metrics() is Some(_) else { return }
  // Large cancelling endpoints amplify changes in how the intervening
  // products are summed before a probability is narrowed.
  let q = @tensail.generate([1, 32], i => {
    if i == 0 || i == 31 {
      512.0
    } else {
      1.0
    }
  })
  let k = @tensail.generate([2, 32], i => {
    if i == 0 {
      512.0
    } else if i == 31 {
      -512.0
    } else if i < 32 {
      1.0 / 128.0
    } else {
      0.0
    }
  })
  let v = @tensail.generate([2, 32], i => if i < 32 { 1.0 } else { 0.0 })
  let args = [q, k, v]
  let attention = @tensail.capture(args, xs => {
    [xs[0].matmul(xs[1].t()).softmax().matmul(xs[2])]
  })
  let inputs = args.map(x => x.to_metal())
  for dtype in [@tensail.F16, BF16] {
    let p = attention.autocast(dtype)
    let separate = p.metal(fuse=false).run(inputs)[0].download()
    let fused = p.metal().run(inputs)[0].download()
    assert_close(fused, separate.to_array(), atol=1.0e-6)
  }
}
