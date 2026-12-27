///|
/// Compare each replay against explicit low-precision operand conversion.
fn check_mixed(
  plan : @tensail.Plan,
  inputs : Array[@tensail.Tensor],
  expected : Array[@tensail.Tensor],
) -> Unit raise {
  let host = plan.run(inputs)
  assert_eq(host.length(), expected.length())
  for i, y in host {
    assert_eq(y.dtype(), @tensail.F32)
    assert_eq(y.shape(), expected[i].shape())
    assert_close(y, expected[i].to_array(), atol=1.0e-5)
  }
  if @tensail.metal_metrics() is Some(_) {
    let args = inputs.map(x => x.detach().to_metal())
    for fuse in [false, true] {
      let results = plan.metal(fuse~).run(args)
      for i, result in results {
        let y = result.download()
        assert_eq(y.shape(), expected[i].shape())
        assert_close(y, expected[i].to_array(), atol=1.0e-5)
      }
    }
  }
}

///|
test "autocast shares half operands, retains Float32 bias and accumulates above half range" {
  let g = @tensail.Graph()
  let x = g.input([3, 5])
  let w = g.input([7, 5])
  let b = g.input([7])
  let y = x.linear(w, bias=b)
  let z = x.matmul(w.t())
  let base = g.compile([z, y, y.softmax(), y.mean()])
  let a = @tensail.arange(15).reshape([5, 3]).t().shift(-4.0017)
  let weight = @tensail.arange(35).reshape([7, 5]).scale(0.037)
  let bias = @tensail.ones([7]).scale(0.005003)
  let args = [a, weight, bias]
  for dtype in [@tensail.F16, BF16] {
    let plan = base.autocast(dtype)
    let expected = a
      .cast(dtype)
      .cast(F32)
      .matmul(weight.cast(dtype).cast(F32).t())
    let logits = expected.add(bias)
    check_mixed(plan, args, [expected, logits, logits.softmax(), logits.mean()])
    assert_eq(
      plan.metal_summary().operations - base.metal_summary().operations,
      2,
    )
    // Two independent buffers of 15 and 35 halfs, rounded to whole words.
    assert_eq(
      plan.metal_summary().intermediate_bytes -
      base.metal_summary().intermediate_bytes,
      104L,
    )
    check_mixed(base.autocast(BF16).autocast(dtype), args, [
      expected,
      logits,
      logits.softmax(),
      logits.mean(),
    ])
    assert_true(
      failure(() => plan.run(args.map(t => t.cast(dtype))))
      is @tensail.DTypeError(_),
    )
  }
  assert_true(failure(() => base.autocast(F32)) is @tensail.DTypeError(_))
  let k = @tensail.Graph()
  let dot = k.input([3]).matmul(k.input([3]))
  let wide = k.compile([dot]).autocast(F16)
  check_mixed(
    wide,
    [@tensail.ones([3]).scale(256), @tensail.ones([3]).scale(128)],
    [@tensail.scalar(98304)],
  )
}

///|
test "packed VJPs distinguish forward-only autocast from casting the joint plan" {
  let a = @tensail.tensor([0.5131, -2.554, 0.00323], [3], requires_grad=true)
  let w = @tensail.arange(6).shift(0.119).reshape([3, 2]).track()
  let seed = @tensail.tensor([0.197321, -0.429137], [2])
  let p = @tensail.capture([a, w], xs => [xs[0].matmul(xs[1])])
  for dtype in [@tensail.F16, BF16] {
    let xq = a.cast(dtype).cast(F32)
    let wq = w.cast(dtype).cast(F32)
    let y = xq.matmul(wq)
    let fwd = p.autocast(dtype)
    let eager = fwd.run([a, w])[0].backward(seed~)
    let dx = seed.matmul(wq.t())
    let dw = xq.reshape([3, 1]).matmul(seed.reshape([1, 2]))
    assert_close(eager.get(a), dx.to_array())
    assert_close(eager.get(w), dw.to_array())
    check_mixed(fwd.with_gradients([0, 1], seed=true), [a, w, seed], [y, dx, dw])
    let joint = p.with_gradients([0, 1], seed=true).autocast(dtype)
    let v = seed.cast(dtype).cast(F32)
    check_mixed(joint, [a, w, seed], [
      y,
      v.matmul(wq.t()),
      xq.reshape([3, 1]).matmul(v.reshape([1, 2])),
    ])
  }
}

///|
test "mixed dynamic matrix products handle independent batches and empty contractions" {
  let p = @tensail.DynamicPlan(
    [
      [Symbol("B"), Fixed(1), Fixed(3), Symbol("K")],
      [Fixed(1), Symbol("H"), Symbol("K"), Fixed(5)],
    ],
    (_, xs) => [xs[0].matmul(xs[1])],
  )
  let rng = @tensail.generator(1337UL)
  for dtype in [@tensail.F16, BF16] {
    let amp = p.autocast(dtype)
    for
      (batch, heads, k) in [
        (2, 3, 7),
        (0, 3, 4),
        (2, 3, 0),
        (2, 1, 5),
        (1, 1, 7),
        (2, 3, 7),
      ] {
      let a = @tensail.randn([batch, 1, 3, k], rng~)
      let b = @tensail.randn([1, heads, k, 5], rng~)
      let plan = amp.prepare([a, b])
      check_mixed(plan, [a, b], [
        a.cast(dtype).cast(F32).matmul(b.cast(dtype).cast(F32)),
      ])
    }
    assert_eq(amp.stats().hits, 1L)
  }
  assert_eq(p.stats().entries, 0)
}
