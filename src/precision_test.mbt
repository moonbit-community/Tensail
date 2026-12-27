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
    check_plan_outputs(plan, args, [
      expected,
      logits,
      logits.softmax(),
      logits.mean(),
    ])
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
    check_plan_outputs(base.autocast(BF16).autocast(dtype), args, [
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
  check_plan_outputs(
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
    check_plan_outputs(fwd.with_gradients([0, 1], seed=true), [a, w, seed], [
      y, dx, dw,
    ])
    let joint = p.with_gradients([0, 1], seed=true).autocast(dtype)
    let v = seed.cast(dtype).cast(F32)
    check_plan_outputs(joint, [a, w, seed], [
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
      check_plan_outputs(plan, [a, b], [
        a.cast(dtype).cast(F32).matmul(b.cast(dtype).cast(F32)),
      ])
    }
    assert_eq(amp.stats().hits, 1L)
  }
  assert_eq(p.stats().entries, 0)
}

///|
test "full and partial SIMD tiles handle transposes and independently broadcast batches" {
  guard @tensail.metal_metrics() is Some(_) else { return }
  let rng = @tensail.generator(3737UL)
  for
    (m, n, k) in [
      (32, 64, 24),
      (33, 35, 17),
      (63, 65, 7),
      (32, 32, 1),
      (40, 64, 32),
      (32, 35, 64),
      (32, 64, 15),
    ] {
    let a = @tensail.randn([2, 1, m, k], rng~)
    let b = @tensail.randn([1, 3, k, n], rng~)
    for dtype in [@tensail.F16, BF16] {
      let expected = a
        .cast(dtype)
        .cast(F64)
        .matmul(b.cast(dtype).cast(F64))
        .to_array()
      for
        (ta, tb) in [(true, true), (true, false), (false, true), (false, false)] {
        let x = if ta { a.t() } else { a }
        let y = if tb { b.t() } else { b }
        let g = @tensail.Graph()
        let z = g
          .input(x.shape())
          .matmul(g.input(y.shape()), transpose_a=ta, transpose_b=tb)
        let plan = g.compile([z]).autocast(dtype)
        let out = plan.metal().run([x.to_metal(), y.to_metal()])[0].download()
        assert_close(out, expected, atol=1.0e-5)
        if @tensail.metal_compact_available() {
          let compact = plan.metal(compact=[0, 1])
          let direct = compact.run([
            x.cast(dtype).to_metal(),
            y.cast(dtype).to_metal(),
          ])[0].download()
          assert_close(direct, expected, atol=1.0e-5)
        }
      }
    }
  }
}

///|
test "compact Metal uploads preserve bits, offsets, strides and exact byte counts" {
  guard @tensail.metal_compact_available() else { return }
  let bytes = FixedArray::make(131072, b'\x00')
  for i in 0..<65536 {
    bytes.unsafe_write_uint16_le(i * 2, i.to_uint16())
  }
  for dtype in [@tensail.F16, BF16] {
    let x = @tensail.from_bytes_le(Bytes::from_array(bytes), [65536], dtype~)
    for t in [x, x.slice(0, 1, 6), x.flip(0), x.slice(0, 1, 1)] {
      let before = @tensail.metal_metrics().unwrap()
      let y = t.to_metal()
      assert_eq(y.dtype(), dtype)
      assert_eq(compact_bytes(y.download()), compact_bytes(t))
      let after = @tensail.metal_metrics().unwrap()
      assert_eq(after.uploaded_bytes - before.uploaded_bytes, t.nbytes())
      assert_eq(after.downloaded_bytes - before.downloaded_bytes, t.nbytes())
    }
  }
}

///|
test "prepacking respects aliases, dtype checks, and mixed consumers" {
  guard @tensail.metal_metrics() is Some(_) else { return }
  let g = @tensail.Graph()
  let x = g.input([3, 5])
  let w = g.input([5, 5])
  let y = x.matmul(w.detach())
  let a = @tensail.arange(15).reshape([3, 5])
  let b = @tensail.arange(25).reshape([5, 5]).scale(0.11111)
  for dtype in [@tensail.F16, BF16] {
    let plan = g.compile([y.add(x)]).autocast(dtype)
    let device = plan.metal(compact=[0, 1])
    let format = if @tensail.metal_compact_available() {
      dtype
    } else {
      @tensail.F32
    }
    assert_eq(device.input_dtypes(), [@tensail.F32, format])
    let inputs = [a.to_metal(), b.cast(format).to_metal()]
    let out = device.run(inputs)[0].download()
    assert_close(out, plan.run([a, b])[0].to_array(), atol=1.0e-5)
    assert_true(
      failure(() => plan.metal(compact=[2])) is @tensail.IndexError(_),
    )
    if format != F32 {
      assert_eq(device.summary().steps, plan.metal_summary().steps - 1)
      assert_true(
        failure(() => device.run([inputs[0], b.to_metal()]))
        is @tensail.DTypeError(_),
      )
      assert_true(
        failure(() => plan.metal().run(inputs)) is @tensail.DTypeError(_),
      )
    }
    let escaped = g.compile([y, w.detach().reshape([25])]).autocast(dtype)
    assert_eq(escaped.metal(compact=[0, 1]).input_dtypes(), [format, F32])
  }
}

///|
test "rejected autocast inputs cannot displace a valid dynamic plan" {
  let plan = @tensail.DynamicPlan::capture(
    [[Symbol("N"), Fixed(3)]],
    xs => [xs[0].matmul(xs[0].t())],
    capacity=1,
  ).autocast(F16)
  let a = @tensail.ones([2, 3])
  let cached = plan.prepare([a])
  let before = plan.stats()
  for n in [2, 4] {
    let x = @tensail.ones([n, 3], dtype=F64)
    assert_true(failure(() => plan.prepare([x])) is @tensail.DTypeError(_))
    assert_true(failure(() => plan.run([x])) is @tensail.DTypeError(_))
  }
  assert_eq(plan.stats(), before)
  assert_true(physical_equal(cached, plan.prepare([a])))
}

///|
test "odd-width products keep partial sums and outputs at Float32 precision" {
  let rng = @tensail.generator(50701227UL)
  let x = @tensail.randn([11, 13], rng~)
  let w = @tensail.randn([7, 13], rng~)
  let p = @tensail.capture([x, w], xs => [xs[0].linear(xs[1])])
  for dtype in [@tensail.F16, BF16] {
    let expected = x.cast(dtype).cast(F32).matmul(w.cast(dtype).cast(F32).t())
    check_plan_outputs(p.autocast(dtype), [x, w], [expected])
  }
}

///|
test "shared weight VJPs reuse packed inputs through flattening" {
  let rng = @tensail.generator(1536UL)
  let x = @tensail.randn([4, 3, 7], rng~)
  let w = @tensail.randn([5, 7], rng~)
  let dy = @tensail.randn([4, 3, 5], rng~)
  let p = @tensail.capture([x, w], xs => [xs[0].linear(xs[1])])
  for dtype in [@tensail.F16, BF16] {
    let a = x.cast(dtype).cast(F32)
    let b = w.cast(dtype).cast(F32)
    let y = a.linear(b)
    let grad = dy.reshape([12, 5]).t().matmul(a.reshape([12, 7]))
    let joint = p.autocast(dtype).with_gradients([1], seed=true)
    let args = [x, w, dy]
    check_plan_outputs(joint, args, [y, grad])
    let all = p.with_gradients([0, 1], seed=true).autocast(dtype)
    let rounded = dy.cast(dtype).cast(F32)
    check_plan_outputs(all, args, [
      y,
      rounded.matmul(b),
      rounded.reshape([12, 5]).t().matmul(a.reshape([12, 7])),
    ])
    // The seed supplies one extra packed buffer, shared by both adjoints.
    assert_eq(
      all.metal_summary().intermediate_bytes,
      joint.metal_summary().intermediate_bytes + dy.cast(dtype).nbytes(),
    )
    assert_eq(
      joint.metal_summary().intermediate_bytes,
      p.autocast(dtype).metal_summary().intermediate_bytes,
    )
    if @tensail.metal_compact_available() {
      let device = joint.metal(compact=[0, 1])
      assert_eq(device.summary().scratch_bytes, 0L)
      let result = device.run([
        x.cast(dtype).to_metal(),
        w.cast(dtype).to_metal(),
        dy.to_metal(),
      ])
      assert_close(result[1].download(), grad.to_array(), atol=1.0e-5)
    }
  }
}

///|
test "operand packing cannot make an invalid no-copy view appear dense" {
  let sample = @tensail.ones([2, 3])
  let strided = @tensail.arange(6).reshape([3, 2]).t()
  let p = @tensail.capture([sample], xs => {
    let v = xs[0].view([6]).reshape([2, 3])
    [v.matmul(xs[0].t())]
  }).autocast(BF16)
  assert_true(failure(() => p.run([strided])) is @tensail.ShapeError(_))
}
