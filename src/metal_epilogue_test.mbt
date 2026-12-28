///|
test "convolution and indexed reads fuse pointwise tails without stealing shared values" {
  let key = @tensail.RandomKey(192UL)
  for convolution in [true, false] {
    let graph = @tensail.Graph()
    let shape = [2, 3, 7, 5]
    let x = conv_values(shape, 43UL)
    let b = conv_values([1, 3, 1, 1], 47UL)
    let input = graph.input(shape)
    let grids = []
    let xs = [x, b]
    let bias = graph.input(b.shape())
    let y = if convolution {
      let w = conv_values([3, 3, 3, 3], 51UL)
      xs.push(w)
      input.conv2d(graph.input(w.shape()), padding=(1, 1))
    } else {
      let ids = @tensail.indices([2, 1, 2], [3])
      grids.push(ids)
      input.index_select(1, graph.index_input(ids.shape()))
    }
    let residual = y.add(bias).silu().mul(input).dropout(0.4)
    let fused = graph.compile([residual])
    let shared = graph.compile([residual, y])
    assert_eq(fused.metal_summary().steps, 1)
    assert_eq(fused.metal_summary().intermediate_bytes, 0L)
    assert_eq(fused.metal_summary(fuse=false).steps, 5)
    assert_eq(shared.metal_summary().steps, 2)
    guard @tensail.metal_metrics() is Some(_) else { continue }
    let args = xs.map(t => t.to_metal())
    let indices = grids.map(t => t.to_metal())
    for p in [fused, shared] {
      let expected = p.run(xs, indices=grids, key~)
      for fuse in [false, true] {
        let gpu = p.metal(fuse~)
        let first = gpu.submit(args, indices~, key~)
        let next = gpu.submit(args, indices~, key=key.advance())
        ignore(next.wait())
        for i, t in first.wait() {
          assert_close(t.download(), expected[i].to_array(), atol=2.0e-6)
        }
      }
    }
  }
}

///|
test "mixed products fuse dropout into packing and consume odd tiles with a bias and activation" {
  let key = @tensail.RandomKey(284UL)
  for (m, k, n) in [(3, 7, 11), (35, 17, 67), (32, 32, 32)] {
    let g = @tensail.Graph()
    let xs = [
      conv_values([m, k], 91UL),
      conv_values([n, k], 93UL),
      conv_values([n], 95UL),
    ]
    let args = xs.map(x => g.input(x.shape()))
    let activated = args[0].relu().dropout(0.5)
    let z = activated.linear(args[1], bias=args[2]).silu().dropout(0.5)
    let f = g.compile([z])
    assert_eq(f.metal_summary().steps, if m < 32 { 2 } else { 3 })
    for plan in [f, f.autocast(F16), f.autocast(BF16)] {
      if plan.metal_summary().operations > f.metal_summary().operations {
        assert_eq(plan.metal_summary().steps, 3)
        assert_eq(
          plan.metal_summary().intermediate_bytes,
          (((m * k + 1) / 2 + (n * k + 1) / 2) * 4).to_int64(),
        )
      }
      guard @tensail.metal_metrics() is Some(_) else { continue }
      let host = plan.run(xs, key~)[0]
      for fuse in [false, true] {
        let gpu = plan.metal(fuse~, compact=[0, 1])
        let types = gpu.input_dtypes()
        assert_eq(types[0], @tensail.F32)
        let inputs = Array::makei(xs.length(), i => {
          xs[i].cast(types[i]).to_metal()
        })
        let got = gpu.run(inputs, key~)[0].download()
        assert_close(got, host.to_array(), atol=3.0e-6)
      }
    }
  }
}

///|
test "indexed loads feed reductions and packed products without a materialized table slice" {
  let g = @tensail.Graph()
  let table = conv_values([71, 33], 49UL)
  let b = conv_values([33], 83UL)
  let w = conv_values([33, 5], 55UL)
  let ids = @tensail.indices(Array::makei(411, i => (i * 71 + i % 13) % 67), [
    3, 137,
  ])
  let t = g.input(table.shape())
  let bias = g.input(b.shape())
  let proj = g.input(w.shape())
  let rows = t
    .embedding(g.index_input(ids.shape()))
    .add(bias)
    .relu()
    .dropout(0.5)
  let mean = g.compile([rows.mean(axis=1)])
  let sum = g.compile([rows.sum()])
  let product = g.compile([rows.matmul(proj)]).autocast(BF16)
  assert_eq(mean.metal_summary().steps, 1)
  assert_eq(mean.metal_summary().scratch_bytes, 0L)
  assert_eq(sum.metal_summary().steps, 2)
  assert_eq(product.metal_summary().steps, 3)
  let key = @tensail.RandomKey(337UL)
  guard @tensail.metal_metrics() is Some(_) else { return }
  let xs = [table, b, w]
  let args = xs.map(x => x.to_metal())
  let indices = [ids.to_metal()]
  for p in [mean, sum, product] {
    let expected = p.run(xs, indices=[ids], key~)[0]
    let got = p.metal().run(args, indices~, key~)[0]
    assert_close(got.download(), expected.to_array(), atol=1.0e-5)
  }
}

///|
test "private activations round once between consecutive products and convolutions" {
  let key = @tensail.RandomKey(342UL)
  for conv in [false, true] {
    let g = @tensail.Graph()
    let shapes = if conv {
      [[2, 17, 7, 9], [19, 17, 3, 3], [19], [5, 19, 1, 1]]
    } else {
      [[37, 19], [41, 19], [41], [7, 41]]
    }
    let xs = shapes.map(s => conv_values(s, 59UL))
    let a = shapes.map(s => g.input(s))
    let y = if conv {
      a[0].conv2d(a[1], bias=a[2], padding=(1, 1))
    } else {
      a[0].linear(a[1], bias=a[2])
    }
    let act = y.relu().dropout(0.5)
    let out = if conv { act.conv2d(a[3]) } else { act.linear(a[3]) }
    for dtype in [@tensail.F16, BF16] {
      let chain = g.compile([out]).autocast(dtype)
      let shared = g.compile([out, act]).autocast(dtype)
      assert_eq(chain.metal_summary().steps, 5)
      assert_eq(shared.metal_summary().steps, 6)
      guard @tensail.metal_metrics() is Some(_) else { continue }
      let args = xs.map(x => x.to_metal())
      for f in [chain, shared] {
        let separate = f.metal(fuse=false).run(args, key~)
        let fused = f.metal().run(args, key~)
        for i, t in fused {
          assert_eq(t.download().to_array(), separate[i].download().to_array())
        }
      }
    }
  }
}
