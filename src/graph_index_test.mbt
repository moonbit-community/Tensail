///|
fn check_index_replay(
  plan : @tensail.Plan,
  inputs : Array[@tensail.Tensor],
  indices : Array[@tensail.Indices],
  expected : Array[@tensail.Tensor],
) -> Unit raise {
  let host = plan.run(inputs, indices~)
  assert_eq(host.length(), expected.length())
  for i, x in expected {
    assert_eq(host[i].shape(), x.shape())
    assert_close(host[i], x.to_array())
  }
  guard @tensail.metal_metrics() is Some(_) else { return }
  let xs = inputs.map(x => x.detach().to_metal())
  let args = indices.map(x => x.to_metal())
  for fuse in [false, true] {
    let gpu = plan.metal(fuse~)
    let before = @tensail.metal_metrics().unwrap()
    let out = gpu.run(xs, indices=args)
    let after = @tensail.metal_metrics().unwrap()
    assert_eq(after.uploaded_bytes, before.uploaded_bytes)
    assert_eq(after.downloaded_bytes, before.downloaded_bytes)
    assert_eq(after.steps - before.steps, gpu.summary().steps.to_int64())
    for i, x in expected {
      assert_eq(out[i].shape(), x.shape())
      assert_close(out[i].download(), x.to_array())
    }
  }
}

///|
test "index bindings survive capture, expansion, inlining, and joint gradients" {
  let table = @tensail.arange(15).reshape([3, 5]).t().track()
  let sample = @tensail.indices([0, 1], [2])
  let plan = @tensail.capture_indexed([table], [sample, sample], (xs, grids) => {
    let rows = grids[0].reshape([2, 1]).broadcast_to([2, 3]).reshape([3, 2])
    let y = xs[0].embedding(rows)
    let z = xs[0].take(-1, grids[1])
    [y.square().sum().add(z.sum()), y, z]
  })
  assert_eq(plan.index_shapes(), [[2], [2]])
  let g = @tensail.Graph()
  let row = g.index_input([1]).broadcast_to([2])
  let col = g.index_input([2])
  let t = g.input(table.shape())
  let values = g.apply(plan, [t], indices=[row, col])
  let joint = g.compile(values).with_gradients([0]).autocast(F16)
  for i in [0, 3, 4] {
    let rows = @tensail.indices([i], [1])
    let cols = @tensail.indices([2, 0], [2])
    let y = table.embedding(rows.broadcast_to([3, 2]))
    let z = table.index_select(-1, [2, 0])
    let loss = y.square().sum().add(z.sum())
    check_index_replay(joint, [table], [rows, cols], [
      loss,
      y,
      z,
      loss.backward().get(table),
    ])
  }
  assert_true(failure(() => plan.run([table])) is @tensail.InvalidArgument(_))
  assert_true(
    failure(() => @tensail.capture([table], xs => [xs[0].embedding(sample)]))
    is @tensail.CaptureError(_),
  )
  assert_true(
    failure(() => t.gather(0, @tensail.Graph().index_input([2, 2])))
    is @tensail.InvalidArgument(_),
  )
}

///|
test "gather and scatter on partial grids preserve repeated contributions and untouched tails" {
  let x = @tensail.arange(60).reshape([3, 4, 5]).flip(1).track()
  let v = @tensail.arange(18).reshape([2, 3, 3]).track()
  let ids = @tensail.indices([3, 0, 3, 1, 2, 2], [2, 3, 1]).broadcast_to([
    2, 3, 3,
  ])
  let y = x.scatter_add(1, ids, v)
  let z = x.gather(1, ids)
  let loss = y.square().sum().add(z.sum())
  let grads = loss.backward()
  let plan = @tensail.capture_indexed([x, v], [ids], (xs, grids) => {
    let u = xs[0].scatter_add(-2, grids[0], xs[1])
    let s = xs[0].gather(1, grids[0])
    [u.square().sum().add(s.sum()), u, s]
  }).with_gradients([0, 1])
  check_index_replay(plan, [x, v], [ids], [
    loss,
    y,
    z,
    grads.get(x),
    grads.get(v),
  ])
}

///|
test "index buffers round trip every bit and reject bad addresses before submission" {
  let graph = @tensail.Graph()
  let t = graph.input([5, 3])
  let ids = graph.index_input([2])
  let plan = graph.compile([t.index_select(0, ids), t.index_select(1, ids)])
  let bad = @tensail.indices([1, 3], [2])
  let x = @tensail.ones([5, 3])
  // Captures specialize shapes, never values. The bad sample may be
  // replaced by a valid grid at replay without recompilation.
  let captured = @tensail.capture_indexed([x], [bad], (xs, grids) => {
    [xs[0].take(1, grids[0]), grids[0].one_hot(3)]
  })
  let valid = @tensail.indices([0, 2], [2])
  check_index_replay(captured, [x], [valid], [
    x.take(1, valid),
    valid.one_hot(3),
  ])
  assert_true(
    failure(() => captured.run([x], indices=[bad])) is @tensail.IndexError(_),
  )
  assert_true(
    failure(() => plan.run([x], indices=[bad])) is @tensail.IndexError(_),
  )
  guard @tensail.metal_metrics() is Some(_) else {
    assert_true(failure(() => bad.to_metal()) is @tensail.DeviceError(_))
    return
  }
  let raw = [-2147483648, 16777217, -1, 2147483647, 0, 2139095041]
  let values = @tensail.indices(raw, [2, 3]).to_metal()
  assert_eq(values.shape(), [2, 3])
  assert_eq(values.download().to_array(), raw)
  let gpu = plan.metal()
  let input = x.to_metal()
  let before = @tensail.metal_metrics().unwrap().submissions
  for invalid in [bad, @tensail.indices([-1, 2], [2])] {
    assert_true(
      failure(() => gpu.submit([input], indices=[invalid.to_metal()]))
      is @tensail.IndexError(_),
    )
  }
  assert_true(
    failure(() => gpu.run([input], indices=[values])) is @tensail.ShapeError(_),
  )
  assert_eq(before, @tensail.metal_metrics().unwrap().submissions)
}

///|
test "empty and scalar selections preserve the index rank and scatter zeros" {
  let x = @tensail.ones([3, 5]).track()
  let absent = @tensail.indices([-1], [1])
  let empty = absent.broadcast_to([0, 1])
  let empty_grid = x.gather(1, empty)
  let g = @tensail.Graph()
  let i = g.index_input([1]).broadcast_to([0, 1])
  let y = g.input(x.shape()).gather(1, i)
  let f = g.compile([y.sum(), y]).with_gradients([0])
  check_index_replay(f, [x], [absent], [
    empty_grid.sum(),
    empty_grid,
    @tensail.zeros(x.shape()),
  ])
  // Selecting a row still consumes its index even if that row has no channels.
  let zero = @tensail.ones([3, 0])
  assert_true(failure(() => zero.embedding(absent)) is @tensail.IndexError(_))
  for ids in [@tensail.indices([], [2, 0]), @tensail.indices([1], [])] {
    let g = @tensail.Graph()
    let y = g.input(x.shape()).embedding(g.index_input(ids.shape()))
    let plan = g.compile([y.sum(), y]).with_gradients([0])
    let expected = x.embedding(ids)
    let loss = expected.sum()
    check_index_replay(plan, [x], [ids], [
      loss,
      expected,
      loss.backward().get(x),
    ])
  }
}

///|
test "index shapes participate in dynamic contracts, seeds and cache keys" {
  let cache = @tensail.DynamicPlan::capture_indexed(
      [[Symbol("n"), Fixed(5)]],
      [[Symbol("n"), Symbol("k")]],
      (xs, ids) => [xs[0].gather(1, ids[0]).sum()],
    )
    .with_gradients([0], seed=[])
    .autocast(BF16)
  let x = @tensail.arange(10).reshape([2, 5]).track()
  let seed = @tensail.scalar(3.0)
  for k in [1, 4, 1] {
    let ids = @tensail.indices(Array::make(k * 2, k), [2, k])
    let y = x.gather(1, ids).sum()
    let plan = cache.prepare([x, seed], indices=[ids])
    check_index_replay(plan, [x, seed], [ids], [y, y.backward(seed~).get(x)])
  }
  assert_eq(cache.stats().misses, 2L)
  assert_eq(cache.stats().hits, 1L)
  assert_true(
    failure(() => cache.specialize([[2, 5], []], index_shapes=[[3, 1]]))
    is @tensail.ShapeError(_),
  )
  let sym = @tensail.DynamicPlan::indexed(
    [[Fixed(5), Fixed(7)]],
    [[Symbol("N")]],
    (_, xs, ids) => [xs[0].embedding(ids[0])],
  )
  assert_eq(sym.specialize([[5, 7]], index_shapes=[[6]]).output_shapes(), [
    [6, 7],
  ])
}

///|
test "large repeated selections and partial grids have a single ordered writer per destination" {
  let table = conv_values([257, 37], 21UL).track()
  let ids = @tensail.indices(
    Array::makei(1031, i => if i % 3 == 0 { 13 } else { i % 73 }),
    [1031],
  )
  let rows = table.embedding(ids)
  let seed = conv_values(rows.shape(), 39UL)
  let program = @tensail.capture_indexed([table], [ids], (xs, k) => {
    [xs[0].embedding(k[0])]
  }).with_gradients([0], seed=true)
  let grad = rows.backward(seed~).get(table)
  check_index_replay(program, [table, seed], [ids], [rows, grad])
  let input = conv_values([5, 93, 19], 123UL)
  let values = conv_values([4, 213, 13], 41UL)
  let grid = @tensail.indices(
    Array::makei(values.numel(), i => i * 89 % 37),
    values.shape(),
  )
  let y = input.scatter_add(1, grid, values)
  let scatter = @tensail.capture_indexed([input, values], [grid], (xs, k) => {
    [xs[0].scatter_add(1, k[0], xs[1])]
  })
  check_index_replay(scatter, [input, values], [grid], [y])
}

///|
test "embedding padding skips gradients and frequency scaling averages repeated tokens" {
  for n in [4, 71] {
    let table = @tensail.arange(n * 3).reshape([n, 3]).track()
    let ids = @tensail.indices(
      Array::makei(n, i => {
        match i % 4 {
          0 | 1 => 2
          2 => 0
          _ => n - 1
        }
      }),
      [n],
    )
    let seed = @tensail.arange(n * 3).reshape([n, 3])
    let p = @tensail.capture_indexed([table], [ids], (xs, grids) => {
      [
        xs[0].embedding(grids[0], padding_idx=-1, scale_grad_by_freq=true),
        grids[0].one_hot(n),
      ]
    }).with_gradients([0], seed=true)
    let out = table.embedding(ids, padding_idx=n - 1, scale_grad_by_freq=true)
    assert_eq(out.to_array(), table.take(0, ids).to_array())
    let grad = out.backward(seed~).get(table)
    assert_eq(grad.select(0, n - 1).to_array(), [0, 0, 0])
    if n == 4 {
      assert_eq(grad.to_array(), [6, 7, 8, 0, 0, 0, 1.5, 2.5, 3.5, 0, 0, 0])
    }
    check_index_replay(p, [table, seed], [ids], [out, ids.one_hot(n), grad])
    assert_true(
      failure(() => table.embedding(ids, padding_idx=n))
      is @tensail.IndexError(_),
    )
  }
}

///|
test "the log-softmax VJP only substitutes complete single-target rows" {
  let logits = conv_values([2, 3, 259], 99UL).track()
  for
    (axis, shape) in [
      (2, [2, 3, 1]),
      (2, [1, 3, 1]),
      (2, [2, 3, 4]),
      (1, [2, 1, 259]),
    ] {
    let seed = conv_values(shape, 107UL)
    let ids = @tensail.indices(
      Array::makei(seed.numel(), i => {
        if axis == 1 {
          i % 3
        } else {
          i / 2 % 259
        }
      }),
      shape,
    )
    let y = logits.log_softmax().gather(axis, ids)
    let plan = @tensail.capture_indexed([logits], [ids], (xs, grids) => {
      [xs[0].log_softmax().gather(axis, grids[0])]
    }).with_gradients([0], seed=true)
    check_index_replay(plan, [logits, seed], [ids], [
      y,
      y.backward(seed~).get(logits),
    ])
  }
}

///|
test "one hot fuses with a private reduction but a shared target and a nonzero base survive" {
  let x = conv_values([2, 4, 37], 118UL)
  let labels = @tensail.indices([3, 19], [2, 1])
  let ids = labels.broadcast_to([2, 4])
  let dense = ids.one_hot(37)
  let g = @tensail.Graph()
  let input = g.input(x.shape())
  let target = g.index_input(labels.shape()).broadcast_to([2, 4])
  let mask = target.one_hot(37)
  let reduced = mask.mul(input).sum(axis=-1)
  let base = input.scatter_add(
    2,
    target.reshape([2, 4, 1]),
    g.full([2, 4, 1], 1),
  )
  let loss = x.mul(dense).sum(axis=-1)
  let private_plan = g.compile([reduced])
  assert_true(
    private_plan.metal_summary().intermediate_bytes < 2L * 4L * 37L * 4L,
  )
  check_index_replay(private_plan, [x], [labels], [loss])
  let shared = g.compile([reduced, mask, base.silu()])
  check_index_replay(shared, [x], [labels], [loss, dense, x.add(dense).silu()])
}
