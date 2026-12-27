///|
test "a named batch is checked across arguments and the body is specialized once" {
  let sizes = []
  let a = [@tensail.Bounded("N", 0, 16), Fixed(3)]
  let program = @tensail.DynamicPlan([a, [Symbol("N"), Fixed(2)]], (_, xs) => {
    let n = xs[0].shape()[0]
    sizes.push(n)
    [xs[0].reshape([n * 3]), xs[1].sum(axis=1)]
  })
  a[0] = Fixed(99)
  for n in [0, 2, 2, 16, 0] {
    let ys = program.run([@tensail.ones([n, 3]), @tensail.ones([n, 2])])
    assert_eq(ys[0].shape(), [n * 3])
    assert_eq(ys[1].to_array(), Array::make(n, 2.0))
  }
  assert_eq(sizes, [0, 2, 16])
  let before = program.stats()
  assert_eq(before.hits, 2L)
  assert_eq(before.misses, 3L)
  for
    bad in [
      [[3, 3], [2, 2]],
      [[1, 2], [1, 2]],
      [[2], [2, 2]],
      [[17, 3], [17, 2]],
      [[-1, 3], [-1, 2]],
    ] {
    assert_true(
      failure(() => program.specialize(bad)) is @tensail.ShapeError(_),
    )
  }
  assert_true(
    failure(() => program.specialize([])) is @tensail.InvalidArgument(_),
  )
  assert_eq(program.stats(), before)
  assert_eq(sizes.length(), 3)
}

///|
test "least recently used eviction is transactional and snapshots survive it" {
  let p = @tensail.DynamicPlan(
    [[Symbol("n")]],
    (_, x) => [x[0].reshape([-1, 2])],
    capacity=2,
  )
  let shape = [2]
  let first = p.specialize([shape])
  shape[0] = 5
  let second = p.specialize([[4]])
  assert_true(physical_equal(p.specialize([[2]]), first))
  let stats = p.stats()
  assert_true(failure(() => p.specialize([[3]])) is @tensail.ShapeError(_))
  assert_eq(p.stats(), stats)
  ignore(p.specialize([[6]]))
  assert_eq(p.stats().evictions, 1L)
  assert_true(physical_equal(p.specialize([[2]]), first))
  assert_false(physical_equal(p.specialize([[4]]), second))
  assert_eq(p.stats().evictions, 2L)
  p.clear_cache()
  assert_eq(p.stats().entries, 0)
  assert_eq(p.stats().hits, 0L)
  assert_eq(second.run([@tensail.zeros([4])])[0].shape(), [2, 2])
  assert_eq(first.input_shapes(), [[2]])
}

///|
test "dynamic symbolic training rebuilds reduction scales and broadcast gradients" {
  let p = @tensail.DynamicPlan([[Symbol("B"), Fixed(2)], [Fixed(2)]], (g, xs) => {
    let y = xs[0].add(xs[1]).square().mean()
    [y, ..g.gradients(y, xs)]
  })
  for batch in [1, 4, 9, 1] {
    let x = @tensail.ones([2, batch], dtype=F64).t().track()
    let b = @tensail.tensor([1.0, -3.0], [2], dtype=F64, requires_grad=true)
    let out = p.run([x, b])
    let want = x.add(b).square().mean().backward()
    assert_eq(out[0].item(), 4.0)
    assert_close(out[1], want.get(x).to_array())
    assert_close(out[2], want.get(b).to_array())
  }
  assert_eq(p.stats().entries, 3)
}

///|
test "bad contracts and extra inputs fail before a plan enters the cache" {
  for
    dims in [
      [@tensail.Fixed(-1)],
      [Bounded("n", 2, 1)],
      [Bounded("k", 0, 1), Bounded("k", 2, 3)],
      [Symbol("")],
      [Fixed(65536), Fixed(0), Fixed(65536)],
    ] {
    assert_true(
      failure(() => @tensail.DynamicPlan([dims], (_, x) => x))
      is @tensail.ShapeError(_),
    )
  }
  assert_true(
    failure(() => @tensail.DynamicPlan([], (_, x) => x, capacity=0))
    is @tensail.InvalidArgument(_),
  )
  let extra = @tensail.DynamicPlan([], (g, _) => [g.input([])])
  assert_true(
    failure(() => extra.specialize([])) is @tensail.InvalidArgument(_),
  )
  let overflow = @tensail.DynamicPlan(
    [[Symbol("inner"), Fixed(0), Fixed(65536)]],
    (_, x) => x,
  )
  assert_true(
    failure(() => overflow.specialize([[65536, 0, 65536]]))
    is @tensail.ShapeError(_),
  )
  let s = @tensail.DynamicPlan([], (g, _) => [g.full([], 7.5)])
  assert_eq(s.run([])[0].item(), 7.5)
}

///|
test "cached Metal executables can be evicted while a submitted job is in flight" {
  let p = @tensail.DynamicPlan(
    [[Symbol("n"), Fixed(3)]],
    (_, xs) => [xs[0].square().sum(axis=-1)],
    capacity=1,
  )
  guard @tensail.metal_metrics() is Some(_) else {
    assert_true(failure(() => p.metal([[2, 3]])) is @tensail.DeviceError(_))
    return
  }
  let device = p.metal([[2, 3]])
  assert_true(physical_equal(device, p.metal([[2, 3]])))
  let x = @tensail.ones([2, 3]).to_metal()
  let job = device.submit([x])
  let other = p.metal([[5, 3]])
  assert_eq(p.stats().evictions, 1L)
  assert_true(failure(() => other.run([x])) is @tensail.ShapeError(_))
  p.clear_cache()
  assert_eq(job.wait()[0].download().to_array(), [3.0, 3.0])
}

///|
test "a dynamic VJP validates its seed signature and caches the differentiated body" {
  let p = @tensail.DynamicPlan([[Symbol("n")]], (_, xs) => [xs[0].square()])
  let indices = [0]
  let joint = p.with_gradients(indices, seed=[Symbol("m")])
  indices[0] = 8
  assert_true(
    failure(() => joint.specialize([[3], [2]])) is @tensail.ShapeError(_),
  )
  assert_eq(joint.stats().entries, 0)
  let x = @tensail.arange(3)
  let dy = @tensail.tensor([4, -3, 2], [3])
  let values = joint.run([x, dy])
  assert_eq(values[0].to_array(), [0.0, 1.0, 4.0])
  assert_eq(values[1].to_array(), [0.0, -6.0, 8.0])
  assert_eq(joint.run([x, dy.neg()])[1].to_array(), [0.0, 6.0, -8.0])
  assert_eq(joint.stats().hits, 1L)
  assert_eq(p.stats().entries, 0)
}
