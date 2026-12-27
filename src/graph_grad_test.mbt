///|
/// Compare symbolic adjoints against eager autograd, using a different
/// coefficient for every output. Exercise both Metal schedules if present.
fn check_graph_gradients(
  g : @tensail.Graph,
  args : Array[@tensail.Expr],
  y : @tensail.Expr,
) -> Unit raise {
  let seed = g.input(y.shape())
  let gradients = g.gradients(y, args, seed~)
  let plan = g.compile([y] + gradients)
  let inputs = plan
    .input_shapes()
    .map(shape => {
      @tensail.generate(shape, i => (i * 7 % 17 - 5).to_double() * 0.125)
    })
  let tracked = inputs.map(v => v.cast(F64).track())
  let values = plan.run(tracked)
  let eager = values[0].backward(seed=tracked[args.length()])
  for i in 0..<args.length() {
    let expected = eager.get(tracked[i])
    assert_eq(values[i + 1].shape(), expected.shape())
    assert_false(values[i + 1].requires_grad())
    assert_close(values[i + 1], expected.to_array(), atol=1.0e-10, rtol=1.0e-9)
  }
  if @tensail.metal_metrics() is Some(_) {
    compare_metal(plan, inputs, atol=2.0e-5)
  }
}

///|
test "symbolic products reverse vectors, transposes and independently broadcast batches" {
  for
    (a, b) in [([7], [7]), ([7], [3, 7, 5]), ([2, 3, 7], [7]), ([2, 0], [0, 3])] {
    let g = @tensail.Graph()
    let x = g.input(a)
    let w = g.input(b)
    check_graph_gradients(g, [x, w], x.matmul(w))
  }
  for (ta, tb) in [(false, false), (true, false), (true, true), (false, true)] {
    let g = @tensail.Graph()
    let x = g.input(if ta { [2, 1, 7, 5] } else { [2, 1, 5, 7] })
    let w = g.input(if tb { [1, 3, 4, 7] } else { [1, 3, 7, 4] })
    let result = x.matmul(w, transpose_a=ta, transpose_b=tb)
    check_graph_gradients(g, [x, w], result.tanh())
  }
}

///|
test "symbolic VJPs combine shared paths, row reductions and activations" {
  let g = @tensail.Graph()
  let x = g.input([3, 5])
  let w = g.input([4, 5])
  let b = g.input([4])
  let a = x.linear(w, bias=b)
  let y = a.gelu().add(a.relu()).sub(a.silu()).div(a.sigmoid().shift(1))
  let z = y.softmax().mul(y.log_softmax()).sum(axis=0).mean()
  check_graph_gradients(g, [x, w, b], z)
  let h = @tensail.Graph()
  let u = h.input([2, 1])
  let v = u.broadcast_to([3, 2, 7]).reshape([3, 14])
  let t = v.square().mul(v).exp().log().shift(3).sqrt()
  check_graph_gradients(h, [u], t.mean(axis=1, keepdim=true))
}

///|
test "symbolic derivatives agree with centered finite differences" {
  let graph = @tensail.Graph()
  let x = graph.input([2, 3])
  let z = x.matmul(x, transpose_b=true).silu().log_softmax()
  let loss = z.square().mean()
  let dx = graph.gradients(loss, [x])[0]
  let p = graph.compile([loss, dx])
  let data = [0.3, -0.6, 1.1, 0.75, 2.0, -0.2]
  fn evaluate(
    values : Array[Double],
  ) -> Array[@tensail.Tensor] raise @tensail.TensorError {
    p.run([@tensail.tensor(values, [2, 3], dtype=F64)])
  }
  let h = 1.0e-6
  let finite = Array::makei(data.length(), i => {
    let v = data.copy()
    v[i] += h
    let high = evaluate(v)[0].item()
    v[i] = data[i] - h
    (high - evaluate(v)[0].item()) / (2 * h)
  })
  assert_close(evaluate(data)[1], finite, atol=1.0e-8, rtol=1.0e-7)
}

///|
test "missing inputs, mixed graphs and non-scalar seeds are explicit errors" {
  let g = @tensail.Graph()
  let a = g.input([3])
  let b = g.input([3])
  let loss = a.square().sum()
  let y = @tensail.Graph().input([3])
  assert_true(failure(() => g.gradients(a, [a])) is @tensail.GradientError(_))
  assert_true(
    failure(() => g.gradients(loss, [a, b])) is @tensail.GradientError(_),
  )
  assert_true(
    failure(() => g.gradients(loss, [y])) is @tensail.InvalidArgument(_),
  )
  assert_true(
    failure(() => g.gradients(loss, [a], seed=b)) is @tensail.GradientError(_),
  )
  assert_true(
    failure(() => g.gradients(a, [a], seed=y)) is @tensail.InvalidArgument(_),
  )
  let p = g.compile(g.gradients(loss, [a]))
  assert_eq(p.run([@tensail.arange(3), @tensail.ones([3])])[0].to_array(), [
    0, 2, 4,
  ])
}

///|
test "a full regression update replays with resident parameters and no intermediate transfers" {
  let g = @tensail.Graph()
  let data = g.input([4, 2])
  let target = g.input([4, 1])
  let w = g.input([1, 2])
  let b = g.input([1])
  let loss = data.linear(w, bias=b).sub(target).square().mean()
  let grads = g.gradients(loss, [w, b])
  let step = g.compile([
    w.sub(grads[0].scale(0.5)),
    b.sub(grads[1].scale(0.5)),
    loss,
  ])
  let x = @tensail.tensor([1, 0, 0, 1, -1, 0, 0, -1], [4, 2])
  let y = @tensail.tensor([3, -2, -1, 4], [4, 1])
  let initial = [@tensail.zeros([1, 2]), @tensail.zeros([1])]
  let mut host = initial
  for _ in 0..<22 {
    host = step.run([x, y, host[0], host[1]])
  }
  assert_close(host[0], [2, -3])
  assert_close(host[1], [1])
  assert_true(host[2].item() < 1.0e-9)
  // Inline the same update without requesting losses for earlier steps.
  let group = @tensail.Graph()
  let features = group.input(x.shape())
  let targets = group.input(y.shape())
  let mut params = initial.map(t => group.input(t.shape()))
  for _ in 0..<22 {
    params = group.apply(step, [features, targets, params[0], params[1]])
  }
  let epoch = group.compile(params)
  let packed = epoch.run([x, y] + initial)
  for i, value in packed {
    assert_close(value, host[i].to_array())
  }
  assert_true(epoch.metal_summary().steps < 22 * step.metal_summary().steps)
  guard @tensail.metal_metrics() is Some(_) else { return }
  let program = step.metal()
  let inputs = x.to_metal()
  let labels = y.to_metal()
  let start_values = initial.map(t => t.to_metal())
  let mut state = start_values
  let start = @tensail.metal_metrics().unwrap()
  for _ in 0..<22 {
    state = program.run([inputs, labels, state[0], state[1]])
  }
  let finish = @tensail.metal_metrics().unwrap()
  assert_eq(finish.submissions - start.submissions, 22L)
  assert_eq(finish.failed, start.failed)
  assert_eq(finish.uploaded_bytes, start.uploaded_bytes)
  assert_eq(finish.downloaded_bytes, start.downloaded_bytes)
  let together = epoch.metal().run([inputs, labels] + start_values)
  let end = @tensail.metal_metrics().unwrap()
  assert_eq(end.submissions - finish.submissions, 1L)
  assert_eq(end.uploaded_bytes, start.uploaded_bytes)
  assert_eq(end.downloaded_bytes, start.downloaded_bytes)
  for i, v in state {
    assert_close(v.download(), host[i].to_array())
    assert_close(together[i].download(), host[i].to_array())
  }
}

///|
test "residual normalization fuses both sides of the row and differentiates the suffix" {
  for center in [true, false] {
    let graph = @tensail.Graph()
    let x = graph.input([2, 3, 7])
    let residual = graph.input([2, 3, 7])
    let scale = graph.input([3, 7])
    let bias = graph.input([7])
    let sum = x.add(residual)
    let y = if center { sum.layer_norm([3, 7]) } else { sum.rms_norm([3, 7]) }
    let out = y.mul(scale).add(bias)
    let p = graph.compile([out])
    assert_eq(p.metal_summary().steps, 1)
    assert_eq(p.metal_summary().scratch_bytes, 0L)
    assert_eq(p.metal_summary(fuse=false).steps, 4)
    assert_eq(graph.compile([out, y]).metal_summary().steps, 2)
    if @tensail.metal_metrics() is Some(_) {
      compare_metal(
        p,
        p
        .input_shapes()
        .map(s => @tensail.generate(s, i => (i % 7 - 2).to_double() * 0.25)),
      )
    }
    check_graph_gradients(graph, [x, residual, scale, bias], out)
  }
}

///|
test "normalization backward retains low variance on large offsets" {
  let g = @tensail.Graph()
  let x = g.input([3, 7])
  let seed = g.input([3, 7])
  let layer = x.layer_norm([7])
  let rms = x.rms_norm([7])
  let p = g.compile([
    g.gradients(layer, [x], seed~)[0],
    g.gradients(rms, [x], seed~)[0],
  ])
  let a = @tensail.generate([3, 7], i => {
    let v = (i % 11 - 4).to_double()
    match i / 7 {
      0 => 1.0e6 + v * 0.125
      1 => 1.0e6 + v * 0.25
      _ => v * 1.0e20
    }
  })
  let s = @tensail.generate([3, 7], i => (i % 9 - 5).to_double() * 0.25)
  let tracked = a.cast(F64).track()
  let expected = [
    tracked.layer_norm([7]).backward(seed=s.cast(F64)).get(tracked),
    tracked.rms_norm([7]).backward(seed=s.cast(F64)).get(tracked),
  ]
  fn verify(values : Array[@tensail.Tensor]) -> Unit raise {
    for i, value in values {
      assert_close(value, expected[i].to_array(), atol=2.0e-6)
      // A zero gradient would also pass a fixed absolute tolerance here.
      assert_close(
        value.select(0, 2).scale(1.0e20),
        expected[i].select(0, 2).scale(1.0e20).to_array(),
        atol=2.0e-6,
      )
    }
  }
  verify(p.run([a, s]))
  if @tensail.metal_metrics() is Some(_) {
    verify(p.metal().run([a.to_metal(), s.to_metal()]).map(t => t.download()))
  }
}

///|
test "a detached branch stops both symbolic and eager edges without a device copy" {
  let g = @tensail.Graph()
  let x = g.input([3])
  let frozen = x.square().detach()
  let loss = frozen.mul(x).sum()
  let dx = g.gradients(loss, [x])[0]
  let p = g.compile([loss, dx, frozen, x.detach()])
  let input = @tensail.tensor([1, -2, 3], [3], requires_grad=true)
  let outputs = p.run([input])
  assert_eq(outputs[0].backward().get(input).to_array(), [1, 4, 9])
  assert_eq(outputs[1].to_array(), [1, 4, 9])
  assert_false(outputs[1].requires_grad())
  assert_false(outputs[2].requires_grad())
  assert_true(outputs[3].shares_storage(input))
  assert_true(
    failure(() => g.gradients(dx.sum(), [x])) is @tensail.GradientError(_),
  )
  assert_eq(g.compile([x.detach()]).metal_summary().steps, 0)
  assert_eq(g.compile([loss]).metal_summary().steps, 1)
  if @tensail.metal_metrics() is Some(_) {
    compare_metal(p, [input.detach()])
  }
}

///|
test "shared matrix gradients contract all rows before narrowing" {
  let x = @tensail.full([2, 1, 1], 256, dtype=F16)
  let w = @tensail.ones([1, 1], dtype=F16)
  let seed = @tensail.tensor([256, -256], x.shape(), dtype=F16)
  let plan = @tensail.capture([x, w], xs => [xs[0].linear(xs[1])])
  let joint = plan.with_gradients([1], seed=true)
  // Each batch contribution separately overflows Float16.
  assert_eq(joint.run([x, w, seed])[1].item(), 0)
  for
    (a, b, tb) in [
      ([2, 3, 5, 7], [4, 7], true),
      ([4, 3, 7], [7, 5], false),
      ([0, 2, 7], [7, 3], false),
      ([2, 0, 7], [3, 7], true),
      ([3, 2, 0], [0, 4], false),
    ] {
    let g = @tensail.Graph()
    let left = g.input(a)
    let right = g.input(b)
    let y = left.matmul(right, transpose_b=tb)
    check_graph_gradients(g, [left, right], y)
    let p = g.compile([y]).with_gradients([1], seed=true)
    assert_eq(p.metal_summary().intermediate_bytes, 0L)
  }
}

///|
test "multi-axis plans and adjoints reduce contiguous, disjoint and empty dimensions" {
  for
    (shape, axes) in [
      ([2, 3, 7, 5], [0, -2]),
      ([3, 11, 17], [1, 0]),
      ([2, 1, 7, 3], [1, 3]),
      ([2, 0, 3, 5], [2, 0]),
      ([4, 2, 1], [-1]),
    ] {
    let g = @tensail.Graph()
    let x = g.input(shape)
    check_graph_gradients(g, [x], x.square().mean_axes(axes, keepdim=true))
  }
  let g = @tensail.Graph()
  let x = g.input([33, 2, 257])
  let axes = [-1, 0]
  let a = x.shift(1).sum_axes(axes)
  let b = x.square().mean_axes(axes, keepdim=true)
  let p = g.compile([a, b])
  let t = @tensail.generate(x.shape(), i => (i % 7 - 3).to_double() / 4)
  check_plan_outputs(p, [t], [
    t.shift(1).sum_axes(axes),
    t.square().mean_axes(axes, keepdim=true),
  ])
  assert_true(failure(() => x.sum_axes([0, -3])) is @tensail.ShapeError(_))
  assert_true(failure(() => x.mean_axes([3])) is @tensail.AxisError(_))
}
