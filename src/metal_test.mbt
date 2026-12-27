///|
test "Metal upload, fused replay and readback use a strict device boundary" {
  let g = @tensail.Graph()
  let x = g.input([2, 3])
  let w = g.input([4, 3])
  let bias = g.input([4])
  let y = x.linear(w, bias~).silu().scale(0.25).softmax()
  let plan = g.compile([y])
  let a = @tensail.arange(6).reshape([2, 3]).flip(0)
  let b = @tensail.arange(12).reshape([3, 4]).t().shift(-4)
  let c = @tensail.arange(8).narrow(0, 2, 4)
  assert_true(failure(() => a.cast(F64).to_metal()) is @tensail.DTypeError(_))
  assert_true(failure(() => a.track().to_metal()) is @tensail.GradientError(_))
  guard @tensail.metal_metrics() is Some(_) else {
    assert_true(failure(() => plan.metal()) is @tensail.DeviceError(_))
    assert_true(failure(() => a.to_metal()) is @tensail.DeviceError(_))
    return
  }
  let expected = plan.run([a, b, c])[0]
  let before = @tensail.metal_metrics().unwrap()
  let inputs = [a.to_metal(), b.to_metal(), c.to_metal()]
  let device = plan.metal()
  let out = device.run(inputs)[0]
  assert_eq(out.shape(), [2, 4])
  let after = @tensail.metal_metrics().unwrap()
  assert_eq(after.uploaded_bytes - before.uploaded_bytes, 88L)
  assert_eq(after.downloaded_bytes, before.downloaded_bytes)
  assert_eq(after.steps - before.steps, 2L)
  assert_eq(after.submissions - before.submissions, 1L)
  assert_eq(after.completed - before.completed, 1L)
  assert_close(out.download(), expected.to_array())
  assert_close(
    plan.metal(fuse=false).run(inputs)[0].download(),
    expected.to_array(),
  )
}

///|
#cfg(target="native")
test "a forced graph run must find the graph extension" {
  if @env.get_env_var("TENSAIL_TEST_BACKEND") == Some("Metal") {
    assert_true(@tensail.metal_metrics() is Some(_))
  }
}

///|
fn compare_metal(
  plan : @tensail.Plan,
  inputs : Array[@tensail.Tensor],
  atol~ : Double = 1.0e-5,
) -> Unit raise {
  let args = inputs.map(x => x.to_metal())
  let expected = plan.run(inputs.map(x => x.cast(F64)))
  for fuse in [true, false] {
    let results = plan.metal(fuse~).run(args)
    assert_eq(results.length(), expected.length())
    for i, result in results {
      assert_eq(result.shape(), expected[i].shape())
      assert_close(
        result.download(),
        expected[i].to_array(),
        atol~,
        rtol=5.0e-5,
      )
    }
  }
}

///|
test "Metal arithmetic handles fanout, repeated inputs and multi-axis broadcasting" {
  guard @tensail.metal_metrics() is Some(_) else { return }
  let g = @tensail.Graph()
  let x = g.input([2, 1, 5, 1])
  let y = g.input([3, 1, 7])
  let z = g.input([])
  let a = x.add(y).sub(z)
  let b = a.square().shift(0.25).sqrt()
  let c = a.mul(a).add(b).div(b).scale(0.125)
  let d = c.tanh().sigmoid().gelu().exp().log().silu().relu()
  let args = [
    @tensail.arange(10).reshape([2, 1, 5, 1]).scale(-0.5),
    @tensail.arange(21).reshape([3, 1, 7]).scale(0.25),
    @tensail.scalar(0.75),
  ]
  compare_metal(g.compile([a, d, z, d, a.mul(a), d.log_softmax()]), args)
  compare_metal(
    g.compile([c.mean(axis=1, keepdim=true), b.sum(axis=-1), a.sum()]),
    args,
  )
  let mut chain = a
  for _ in 0..<40 {
    chain = chain.scale(0.5).add(a)
  }
  compare_metal(g.compile([chain]), args)
}

///|
test "Metal dense, transposed, folded and independent batch products" {
  guard @tensail.metal_metrics() is Some(_) else { return }
  for
    (xs, ys) in [
      ([3, 17], [17, 5]),
      ([2, 32, 64], [2, 64, 32]),
      ([2, 16, 32], [32, 32]),
      ([32, 64], [64, 35]),
      ([48, 48], [48, 48]),
      ([127, 128], [128, 128]),
      ([4, 7, 9], [4, 9, 3]),
      ([3, 2, 7, 11], [11, 5]),
      ([2, 1, 17, 21], [3, 21, 19]),
      ([13, 9], [2, 3, 9, 5]),
    ] {
    let x = @tensail.generate(xs, i => (i % 17 - 8).to_double() * 0.125)
    let y = @tensail.generate(ys, i => (i % 23 - 11).to_double() * 0.25)
    for (ta, tb) in [(false, false), (true, false), (true, true), (false, true)] {
      let g = @tensail.Graph()
      let a = if ta { x.t() } else { x }
      let b = if tb { y.t() } else { y }
      let lhs = g.input(a.shape())
      let rhs = g.input(b.shape())
      let out = lhs.matmul(rhs, transpose_a=ta, transpose_b=tb)
      compare_metal(g.compile([out]), [a, b])
    }
  }
  let g = @tensail.Graph()
  let x = g.input([5])
  let m = g.input([5, 5])
  let pair = g.compile([x.matmul(x), m.matmul(x), x.matmul(m), m.matmul(m)])
  compare_metal(pair, [@tensail.arange(5), padded_matrix(5, 5, F32)])
}

///|
test "Metal stable row kernels span SIMD and threadgroup boundaries" {
  guard @tensail.metal_metrics() is Some(_) else { return }
  for width in [1, 31, 64, 65, 127, 256, 511, 1024, 4097] {
    let g = @tensail.Graph()
    let x = g.input([3, width])
    let logits = @tensail.generate([3, width], i => {
      (i % 49 - 24).to_double() * 0.125
    })
    let rows = g.compile([
      x.shift(10000).softmax(),
      x.shift(-10000).log_softmax(),
      x.square().mean(axis=-1),
      x.scale(0.5).sum(axis=0),
    ])
    compare_metal(rows, [logits], atol=2.0e-5)
  }
}

///|
test "Metal empty, identity and zero inner dimension operations" {
  guard @tensail.metal_metrics() is Some(_) else { return }
  let g = @tensail.Graph()
  let x = g.input([2, 0])
  let y = g.input([0, 3])
  let a = @tensail.zeros([2, 0])
  let b = @tensail.zeros([0, 3])
  let before = @tensail.metal_metrics().unwrap()
  compare_metal(g.compile([x, x.relu(), x.softmax()]), [a, b])
  assert_eq(@tensail.metal_metrics().unwrap().submissions, before.submissions)
  compare_metal(g.compile([x.matmul(y), x.sum(), y.sum(axis=0)]), [a, b])
  let mean = g.compile([x.mean()]).metal().run([a.to_metal(), b.to_metal()])
  assert_true(mean[0].download().item().is_nan())
}

///|
test "asynchronous jobs and early drops keep distinct leases through completion" {
  guard @tensail.metal_metrics() is Some(_) else { return }
  let graph = @tensail.Graph()
  let x = graph.input([256, 257])
  let y = x.scale(2).shift(1)
  // The per-row mean cannot reuse a full-sized operand. Keep a real
  // temporary live across dispatches even with last-use recycling.
  let z = y.square().sub(x.mean(axis=-1, keepdim=true))
  let p = graph.compile([z, y, y])
  assert_eq(p.metal_summary(fuse=false).scratch_bytes, 256L * 4L)
  let plan = p.metal(fuse=false)
  @tensail.trim_metal_cache()
  let baseline = @tensail.metal_metrics().unwrap()
  assert_eq(baseline.cached_bytes, 0L)
  let jobs = []
  let saved = @tensail.ones([256, 257]).to_metal()
  for i in 0..<36 {
    let a = @tensail.full([256, 257], i.to_double())
    let job = plan.submit([a.to_metal()])
    if i == 17 {
      @tensail.trim_metal_cache()
    }
    if i % 3 == 0 {
      jobs.push((i, job))
    }
  }
  let last = plan.run([saved])
  let observed = @tensail.metal_metrics().unwrap()
  assert_eq(observed.submissions - baseline.submissions, 37L)
  assert_eq(observed.downloaded_bytes, baseline.downloaded_bytes)
  // Another job can reuse the first job's scratch. It cannot overwrite any
  // user-visible result while earlier submissions are being read in reverse.
  while jobs.pop() is Some((i, job)) {
    let out = job.wait()
    let v = i.to_double()
    let t = v * 2 + 1
    assert_eq(out[0].download().at([255, 256]), t * t - v)
    out[0] = saved
    assert_eq(job.wait()[0].download().at([0, 0]), t * t - v)
    assert_eq(out[1].download().at([3, 7]), t)
    assert_eq(out[2].download().at([-1, -1]), t)
  }
  let before = @tensail.metal_metrics().unwrap()
  for _ in 0..<8 {
    let next = plan.run([last[0]])[0]
    assert_eq(next.download().at([20, 0]), 281)
  }
  let after = @tensail.metal_metrics().unwrap()
  assert_eq(after.failed, baseline.failed)
  // Two distinct outputs and a small mean buffer. The duplicate y aliases.
  assert_eq(after.reuses - before.reuses, 8L * 3L)
  assert_eq(after.allocations, before.allocations)
  assert_true(after.cached_bytes > 0L)
  @tensail.trim_metal_cache()
  assert_eq(@tensail.metal_metrics().unwrap().cached_bytes, 0L)
  assert_eq(last[0].download().at([0, 0]), 8)
  assert_eq(saved.download().at([0, 0]), 1)
}

///|
test "Metal rejects incompatible bindings before submitting any work" {
  guard @tensail.metal_metrics() is Some(_) else { return }
  let graph = @tensail.Graph()
  let plan = graph.compile([graph.input([2, 2]).tanh()]).metal()
  let bad = @tensail.ones([4]).to_metal()
  let before = @tensail.metal_metrics().unwrap()
  assert_true(failure(() => plan.submit([])) is @tensail.InvalidArgument(_))
  assert_true(failure(() => plan.run([bad])) is @tensail.ShapeError(_))
  let after = @tensail.metal_metrics().unwrap()
  assert_eq(after.submissions, before.submissions)
  assert_eq(after.allocations, before.allocations)
}

///|
test "long reductions share a bounded workspace and divide by the true width" {
  let graph = @tensail.Graph()
  let x = graph.input([2, 10003, 3])
  let col = x.scale(0.5).sum(axis=1, keepdim=true)
  let loss = x.square().mean()
  let totals = graph.compile([col, loss])
  let stats = totals.metal_summary()
  assert_eq(stats.steps, 4)
  assert_eq(stats.scratch_slots, 1)
  assert_true(stats.scratch_bytes <= 4096L)
  guard @tensail.metal_metrics() is Some(_) else { return }
  let a = @tensail.generate(x.shape(), i => (i % 37 - 18).to_double() * 0.125)
  compare_metal(totals, [a])
  let b = @tensail.Graph()
  let v = b.input([1024, 4096])
  let p = b.compile([v.scale(1.5).square().mean()])
  assert_eq(p.metal_summary().scratch_bytes, 4096L)
  let z = @tensail.full(v.shape(), 2.0).to_metal()
  assert_eq(p.metal().run([z])[0].download().item(), 9)
}

///|
test "Metal normalization preserves large offsets and long rows without full scratch" {
  let g = @tensail.Graph()
  let x = g.input([3, 4099])
  let norm = x.layer_norm([4099])
  let rms = x.rms_norm([4099])
  let p = g.compile([norm, rms])
  assert_true(failure(() => x.layer_norm([])) is @tensail.ShapeError(_))
  assert_true(failure(() => x.rms_norm([4098])) is @tensail.ShapeError(_))
  assert_true(
    failure(() => x.rms_norm([4099], eps=0.0)) is @tensail.InvalidArgument(_),
  )
  guard @tensail.metal_metrics() is Some(_) else { return }
  let values = @tensail.generate(x.shape(), i => {
    match i / 4099 {
      0 => 1.0e6 + (i % 13).to_double() * 0.125
      1 => 0.0
      _ => (i % 3 - 1).to_double() * 1.0e20
    }
  })
  compare_metal(p, [values])
  let tiny = g.compile([x.layer_norm([4099], eps=1.0e-100)])
  assert_true(failure(() => tiny.metal()) is @tensail.DeviceError(_))
}

///|
test "strided column reductions mask partial tiles and merge nonuniform partitions" {
  guard @tensail.metal_metrics() is Some(_) else { return }
  for (width, cols) in [(31, 9), (32, 8), (33, 11), (10003, 13)] {
    let g = @tensail.Graph()
    let shape = [2, width, cols]
    let x = g.input(shape)
    let b = g.input([cols])
    let y = x.add(b).square().mean(axis=-2, keepdim=true)
    let result = g.compile([y, x.scale(0.5).sum(axis=1)])
    let values = @tensail.generate(shape, i => (i % 37 - 16).to_double() * 0.125)
    let bias = @tensail.arange(cols).scale(0.0625)
    compare_metal(result, [values, bias])
  }
}

///|
test "scalar seeds and broadcast fills need no intermediate Metal buffers" {
  let g = @tensail.Graph()
  let x = g.input([3, 17])
  let dx = g.gradients(x.square().mean(), [x])[0]
  let p = g.compile([dx.add(g.full([17], 0.125))])
  let schedule = p.metal_summary()
  assert_eq(schedule.steps, 1)
  assert_eq(schedule.scratch_bytes, 0L)
  if @tensail.metal_metrics() is Some(_) {
    compare_metal(p, [@tensail.arange(51).reshape([3, 17])])
  }
}

///|
test "short attention keeps scores on chip unless a caller needs them" {
  for
    (queries, keys, dim) in [
      (1, 31, 32),
      (3, 257, 64),
      (8, 513, 128),
      (8, 2047, 32),
      (1, 2048, 64),
    ] {
    let g = @tensail.Graph()
    let q = g.input([2, 1, queries, dim])
    let k = g.input([2, 1, keys, dim])
    let v = g.input([2, 1, keys, dim])
    let score = q.matmul(k, transpose_b=true).scale(0.125)
    let prob = score.softmax()
    let y = prob.matmul(v)
    let p = g.compile([y])
    assert_eq(p.metal_summary().steps, 1)
    assert_eq(p.metal_summary().scratch_bytes, 0L)
    assert_eq(p.metal_summary(fuse=false).steps, 4)
    let visible = g.compile([y, prob, score])
    assert_eq(visible.metal_summary().steps, 4)
    if @tensail.metal_metrics() is Some(_) {
      let args = [
        @tensail.generate(q.shape(), i => (i % 19 - 9).to_double() / 16),
        @tensail.generate(k.shape(), i => (i % 13 - 4).to_double() / 8),
        @tensail.generate(v.shape(), i => (i % 31 - 15).to_double() / 16),
      ]
      compare_metal(p, args)
      compare_metal(visible, args)
    }
  }
}

///|
test "attention selects ordinary products for broadcast, long or reused scores" {
  for
    (qshape, kshape) in [
      ([2, 1, 64], [31, 64]),
      ([9, 64], [31, 64]),
      ([1, 64], [2049, 64]),
      ([64], [32, 64]),
      ([1, 48], [63, 48]),
    ] {
    let g = @tensail.Graph()
    let q = g.input(qshape)
    let k = g.input(kshape)
    let y = q.matmul(k, transpose_b=true).scale(0.125).softmax().matmul(k)
    let plan = g.compile([y])
    assert_eq(plan.metal_summary().steps, 3)
    if @tensail.metal_metrics() is Some(_) {
      compare_metal(plan, [@tensail.ones(qshape), @tensail.ones(kshape)])
    }
  }
  let g = @tensail.Graph()
  let x = g.input([3, 64])
  let z = x.matmul(x, transpose_b=true).scale(0.125).softmax().matmul(x)
  let p = g.compile([z])
  assert_eq(p.metal_summary().steps, 1)
  if @tensail.metal_metrics() is Some(_) {
    compare_metal(p, [
      @tensail.generate(x.shape(), i => 50 + (i % 5).to_double()),
    ])
  }
  check_graph_gradients(g, [x], z)
}

///|
test "private softmax can take over long rows but never an escaping reshape" {
  let g = @tensail.Graph()
  let x = g.input([2, 1])
  let w = g.input([1, 4101])
  let v = g.input([4101, 2])
  let scores = x.matmul(w)
  let prob = scores.scale(0.25).softmax()
  let y = prob.matmul(v)
  let p = g.compile([y])
  let summary = p.metal_summary()
  assert_eq(summary.scratch_bytes, 2L * 4101L * 4L)
  assert_eq(summary.intermediate_bytes, 2L * summary.scratch_bytes)
  let snapshot = scores.reshape([3, 2734])
  let both = g.compile([snapshot, y, prob])
  let snapshots = both.metal_summary()
  assert_eq(snapshots.scratch_bytes, 0L)
  guard @tensail.metal_metrics() is Some(_) else { return }
  let data = @tensail.tensor([1, -2], [2, 1])
  let weights = @tensail.generate(w.shape(), i => (i % 29 - 13).to_double() / 16)
  let values = @tensail.generate(v.shape(), i => (i % 23 - 8).to_double() / 8)
  let args = [data, weights, values]
  compare_metal(p, args)
  compare_metal(both, args)
}

///|
test "a second argument may replace a temporary while live reshape aliases stay intact" {
  let g = @tensail.Graph()
  let a = g.input([23, 23])
  let x = a.matmul(a)
  let z = a.sub(x)
  let f = z.reshape([529])
  let out = f.relu().add(f).reshape([23, 23])
  let p = g.compile([z, out, x.reshape([1, 529])])
  let temp = g.compile([z])
  assert_eq(temp.metal_summary().scratch_bytes, 0L)
  guard @tensail.metal_metrics() is Some(_) else { return }
  let input = @tensail.generate(a.shape(), i => (i % 7 - 3).to_double() * 0.25)
  compare_metal(temp, [input])
  compare_metal(p, [input])
}

///|
test "non-finite values retain eager softmax and rectifier semantics" {
  guard @tensail.metal_metrics() is Some(_) else { return }
  let g = @tensail.Graph()
  let x = g.input([4, 3])
  let p = g.compile([x.softmax(), x.log_softmax(), x.relu()])
  let neg = @double.neg_infinity
  let v = @tensail.tensor(
    [
      neg, 0, 1, neg, neg, neg, 1, @double.infinity, -1, 1, @double.not_a_number,
      3,
    ],
    x.shape(),
  )
  let d = v.to_metal()
  let baseline = p.run([v])
  for fuse in [true, false] {
    for i, output in p.metal(fuse~).run([d]) {
      let want = baseline[i].to_array()
      for j, a in output.download().to_array() {
        let b = want[j]
        if b.is_nan() {
          assert_true(a.is_nan())
        } else if b.is_inf() {
          assert_eq(a, b)
        } else {
          assert_true((a - b).abs() < 1.0e-6)
        }
      }
    }
  }
}

///|
test "finite normalization handles overflow of differences and squared residuals" {
  guard @tensail.metal_metrics() is Some(_) else { return }
  let g = @tensail.Graph()
  let x = g.input([3, 4])
  let p = g.compile([x.layer_norm([4]), x.rms_norm([4])])
  let t = @tensail.tensor(
    [
      3.0e38, -3.0e38, 1.0e38, 0, -2.5e38, 2.5e38, -2.5e38, 2.5e38, 1.0e38, 1.0e38,
      1.0e38, 1.0e38,
    ],
    x.shape(),
  )
  compare_metal(p, [t])
}
