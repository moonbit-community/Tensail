///|
test "a plan is a snapshot with shared outputs and eager gradients" {
  let g = @tensail.Graph()
  let shape = [2, 3]
  let x = g.input(shape)
  let shifted = x.shift(1)
  let w = g.input([2, 3])
  let b = g.input([2])
  let y = shifted.linear(w, bias=b).silu()
  let loss = y.mul(y).add(y).mean()
  let plan = g.compile([loss, y, x, y])
  ignore(g.input([5]))
  shape[0] = 3
  x.shape()[0] = 7
  plan.input_shapes()[0][0] = 8
  plan.output_shapes()[1][1] = 9
  assert_eq(plan.input_shapes(), [[2, 3], [2, 3], [2]])
  assert_eq(plan.output_shapes(), [[], [2, 2], [2, 3], [2, 2]])
  for dtype in [@tensail.F32, F64] {
    let a = padded_matrix(2, 3, dtype).flip(1).track()
    let weight = padded_matrix(3, 2, dtype).t().track()
    let bias = @tensail.tensor([0.5, -0.2], [2], dtype~, requires_grad=true)
    let args = [a, weight, bias]
    let out = plan.run(args)
    let expected = a.shift(1).linear(weight, bias~).silu()
    let reference = expected.square().add(expected).mean()
    assert_true(out[2].shares_storage(a))
    assert_true(out[1].shares_storage(out[3]))
    assert_close(out[1], expected.to_array())
    assert_close(out[0], reference.to_array())
    let grads = out[0].backward()
    let want = reference.backward()
    for input in args {
      assert_close(grads.get(input), want.get(input).to_array())
    }
    let again = plan.run([a.neg(), weight, bias])
    assert_close(
      again[1],
      a.neg().shift(1).linear(weight, bias~).silu().to_array(),
    )
    assert_close(out[1], expected.to_array())
  }
}

///|
test "plan boundaries validate ownership, dimensions and dtypes" {
  let g = @tensail.Graph()
  let x = g.input([2, 3])
  let b = g.input([3])
  let other = @tensail.Graph().input([3])
  assert_true(failure(() => x.add(other)) is @tensail.InvalidArgument(_))
  assert_true(failure(() => g.compile([other])) is @tensail.InvalidArgument(_))
  assert_true(failure(() => g.compile([])) is @tensail.InvalidArgument(_))
  assert_true(failure(() => x.matmul(x)) is @tensail.ShapeError(_))
  assert_true(
    failure(() => b.matmul(x, transpose_a=true)) is @tensail.ShapeError(_),
  )
  assert_true(failure(() => x.linear(x, bias=b)) is @tensail.ShapeError(_))
  assert_true(failure(() => x.mean(axis=2)) is @tensail.AxisError(2, 2))
  assert_true(failure(() => g.input([65536, 65536])) is @tensail.ShapeError(_))
  let plan = g.compile([x.add(b)])
  let a = @tensail.ones([2, 3])
  let v = @tensail.ones([3])
  assert_true(failure(() => plan.run([a])) is @tensail.InvalidArgument(_))
  assert_true(failure(() => plan.run([a, a])) is @tensail.ShapeError(_))
  assert_true(
    failure(() => plan.run([a, v.cast(F64)])) is @tensail.DTypeError(_),
  )
}

///|
test "graph matrix dimensions include vectors and independent batch broadcasts" {
  for
    pair in [
      ([3], [3]),
      ([3], [2, 3, 4]),
      ([4, 3], [3]),
      ([2, 1, 3, 4], [1, 7, 4, 5]),
      ([1, 0, 3], [3, 2]),
      ([2, 0], [0, 3]),
    ] {
    let (a, b) = pair
    let g = @tensail.Graph()
    let out = g.input(a).matmul(g.input(b))
    let left = @tensail.ones(a)
    let right = @tensail.ones(b)
    let result = g.compile([out]).run([left, right])[0]
    assert_eq(out.shape(), result.shape())
    assert_eq(result.to_array(), left.matmul(right).to_array())
  }
}

///|
test "plan compilation and evaluation are iterative" {
  let graph = @tensail.Graph()
  let input = graph.input([])
  let mut y = input
  for _ in 0..<10000 {
    y = y.shift(1)
  }
  let plan = graph.compile([y, input])
  assert_eq(plan.run([@tensail.scalar(9)])[0].item(), 10009)
}

///|
test "only private pointwise values fuse, including internal fanout" {
  let graph = @tensail.Graph()
  let x = graph.input([8, 32])
  let b = graph.input([32])
  let a = x.add(b)
  ignore(a.tanh())
  let y = a.mul(a).add(a.relu()).scale(0.25)
  let plan = graph.compile([y])
  let fused = plan.metal_summary()
  assert_eq(fused.operations, 5)
  assert_eq(fused.steps, 1)
  assert_eq(fused.scratch_bytes, 0L)
  let plain = plan.metal_summary(fuse=false)
  assert_eq(plain.steps, 5)
  assert_eq(plain.intermediate_bytes, 4096L)
  // Even without fusion, the last user can replace a private operand.
  assert_eq(plain.scratch_slots, 1)
  let paired = graph.compile([y, a, a]).metal_summary()
  assert_eq(paired.steps, 2)
  assert_eq(paired.scratch_bytes, 0L)
  let rows = graph.compile([y.softmax()]).metal_summary()
  assert_eq(rows.steps, 1)
}

///|
test "matrix barriers reuse two non-overlapping slots and preserve outputs" {
  let graph = @tensail.Graph()
  let x = graph.input([6, 6])
  let mut y = x
  for _ in 0..<7 {
    y = y.matmul(x)
  }
  let stats = graph.compile([x, y]).metal_summary()
  assert_eq(stats.steps, 7)
  assert_eq(stats.scratch_slots, 2)
  assert_eq(stats.scratch_bytes, 288L)
  assert_eq(stats.intermediate_bytes, 864L)
}

///|
test "dense graph reshapes alias through branches and never steal live storage" {
  let g = @tensail.Graph()
  let x = g.input([2, 3])
  let dense = x.square().reshape([3, 2])
  let flat = dense.reshape([-1])
  let w = g.full([2, 2], 0.5)
  let a = dense.matmul(w).matmul(w).relu()
  let b = flat.reshape([1, 6]).broadcast_to([4, 6]).add(g.full([6], 2))
  let p = g.compile([a, flat, b, dense, x.reshape([6])])
  let input = @tensail.arange(6).reshape([3, 2]).t()
  let outputs = p.run([input])
  assert_true(outputs[1].shares_storage(outputs[3]))
  assert_eq(outputs[1].to_array(), [0, 4, 16, 1, 9, 25])
  assert_eq(outputs[2].shape(), [4, 6])
  assert_eq(outputs[2].at([-1, -1]), 27)
  assert_eq(outputs[0].to_array(), [2, 2, 8.5, 8.5, 17, 17])
  assert_true(failure(() => x.reshape([7])) is @tensail.ShapeError(_))
  assert_true(failure(() => x.broadcast_to([3, 3])) is @tensail.ShapeError(_))
  let constant = @tensail.Graph()
  let c = constant.full([3, 4], 0.5).exp().log()
  let plan = constant.compile([c, c.sum()])
  assert_close(plan.run([])[1], [6])
  if @tensail.metal_metrics() is Some(_) {
    compare_metal(p, [input])
    compare_metal(plan, [])
  }
}

///|
test "CPU tiles respect flipped, broadcast and non-aligned runs without changing snapshots" {
  let g = @tensail.Graph()
  let x = g.input([2, 1, 2053])
  let b = g.input([3, 1])
  let v = g.input([2053])
  let y = x.sub(b).scale(0.25).shift(0.125).relu()
  let out = y.square().add(v).sqrt().div(b).mul(x)
  let p = g.compile([y, out, out.add(y).shift(-1), x])
  for dtype in [@tensail.F32, F64] {
    let a = @tensail.generate(x.shape(), i => (i % 31 - 8).to_double(), dtype~).flip(
      -1,
    )
    let offset = @tensail.tensor([1, 2, 4], b.shape(), dtype~).flip(0)
    let vec = @tensail.ones([2060], dtype~).narrow(0, 5, 2053)
    let snapshot = a.to_array()
    let inputs = [a, offset, vec]
    let tiled = p.run(inputs)
    let plain = p.run(inputs, fuse=false)
    let eager = p.run(inputs.map(t => t.track()))
    for i, t in tiled {
      assert_eq(t.shape(), eager[i].shape())
      assert_eq(t.to_array(), plain[i].to_array())
      assert_eq(t.to_array(), eager[i].to_array())
    }
    assert_true(tiled[3].shares_storage(a))
    assert_false(tiled[0].shares_storage(a))
    assert_false(tiled[0].shares_storage(tiled[1]))
    assert_eq(a.to_array(), snapshot)
    assert_true(eager[1].requires_grad())
    assert_false(tiled[1].requires_grad())
  }
}

///|
test "host fusion stops at shape changes, shared edges and returned views" {
  let g = @tensail.Graph()
  let x = g.input([1025])
  let y = x.shift(1).scale(2)
  let view = y.reshape([1, -1])
  let first = y.mul(y).add(x)
  let b = g.input([2, 1])
  let second = first.shift(3).mul(b).add(view).relu()
  let plan = g.compile([second, view])
  let t = @tensail.arange(1025)
  let v = @tensail.tensor([0.25, -0.5], [2, 1])
  let out = plan.run([t, v])
  let reference = t.shift(1).scale(2)
  let result = reference.square().add(t).shift(3).mul(v).add(reference).relu()
  assert_eq(out[1].to_array(), reference.to_array())
  assert_eq(out[0].to_array(), result.to_array())
}

///|
test "inlined blocks preserve shared inputs, constants, repeated outputs and gradients" {
  let block = @tensail.Graph()
  let x = block.input([3])
  let y = block.input([3])
  let z = x.mul(y)
  let p = block.compile([z, x, z, y.exp()])
  let g = @tensail.Graph()
  let a = g.input([3])
  let b = g.input([])
  assert_true(failure(() => g.apply(p, [a])) is @tensail.InvalidArgument(_))
  assert_true(failure(() => g.apply(p, [a, x])) is @tensail.InvalidArgument(_))
  assert_true(failure(() => g.apply(p, [a, b])) is @tensail.ShapeError(_))
  let out = g.apply(p, [a, a])
  let constant = block.full([3], 1.5)
  let leaf = block.compile([constant])
  let c = g.apply(leaf, [a, a])[0]
  let loss = out[0].add(out[2]).add(out[1]).add(c).sum()
  let dx = g.gradients(loss, [a])[0]
  let plan = g.compile([dx, loss])
  let args = [@tensail.arange(3), @tensail.scalar(0)]
  let result = plan.run(args)
  assert_eq(result[0].to_array(), [1, 5, 9])
  assert_eq(result[1].item(), 17.5)
  if @tensail.metal_metrics() is Some(_) {
    compare_metal(plan, args)
  }
}

///|
/// Check the host and both Metal schedules against independent tensor results.
fn check_plan_outputs(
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
