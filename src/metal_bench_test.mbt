///|
/// Every timed GPU iteration waits for completion. Compile, first use and
/// the initial upload are deliberately outside the resident measurements.
#cfg(target="native")
fn measure_graph(
  b : @bench.T,
  name : String,
  plan : @tensail.Plan,
  args : Array[@tensail.Tensor],
  indices~ : Array[@tensail.Indices] = [],
  key? : @tensail.RandomKey,
) -> Unit {
  guard @tensail.metal_metrics() is Some(_) else { return }
  let inputs = args.map(t => try! t.to_metal())
  let ids = indices.map(t => try! t.to_metal())
  let eager_steps = try! plan.metal(fuse=false)
  let fused = try! plan.metal()
  // Bench::keep retains the last result until the following iteration.
  for program in [fused, eager_steps] {
    b.keep(try! program.run(inputs, indices=ids, key?))
    b.keep(try! program.run(inputs, indices=ids, key?))
  }
  let plain = plan.metal_summary(fuse=false)
  let opt = plan.metal_summary()
  println(
    "\{name} steps \{plain.steps} -> \{opt.steps}, intermediate bytes \{plain.intermediate_bytes} -> \{opt.intermediate_bytes}, scratch bytes \{plain.scratch_bytes} -> \{opt.scratch_bytes}",
  )
  let start = @tensail.metal_metrics().unwrap()
  b.bench(name="\{name} resident unfused", () => {
    b.keep(try! eager_steps.run(inputs, indices=ids, key?))
  })
  b.bench(name="\{name} resident fused", () => {
    b.keep(try! fused.run(inputs, indices=ids, key?))
  })
  let stop = @tensail.metal_metrics().unwrap()
  println(
    "\{name} resident submissions \{stop.submissions - start.submissions}, allocations \{stop.allocations - start.allocations}, reuses \{stop.reuses - start.reuses}, uploaded \{stop.uploaded_bytes - start.uploaded_bytes}, downloaded \{stop.downloaded_bytes - start.downloaded_bytes}",
  )
  b.bench(name="\{name} fused round trip", () => {
    let upload = args.map(x => try! x.to_metal())
    let grids = indices.map(t => try! t.to_metal())
    b.keep(
      try! fused.run(upload, indices=grids, key?).map(t => try! t.download()),
    )
  })
}

///|
#cfg(target="native")
test "five bandwidth-bound operations with a row bias and a residual" (
  b : @bench.T,
) {
  let x = bench_input(1024, 4096)
  let v = try! x.select(0, 1)
  b.bench(name="map eager", () => {
    b.keep(try! x.add(v).scale(0.75).shift(0.25).relu().mul(x))
  })
  let g = @tensail.Graph()
  let a = try! g.input(x.shape())
  let b0 = try! g.input(v.shape())
  let y = try! a.add(b0).scale(0.75).shift(0.25).relu().mul(a)
  let p = try! g.compile([y])
  b.bench(name="map host plan", () => b.keep(try! p.run([x, v])))
  measure_graph(b, "map", p, [x, v])
}

///|
#cfg(target="native")
test "scaled softmax" (b : @bench.T) {
  let x = bench_input(1024, 1024)
  b.bench(name="softmax eager", () => b.keep(try! x.scale(0.125).softmax()))
  let g = @tensail.Graph()
  let y = try! g.input(x.shape()).scale(0.125).softmax()
  measure_graph(b, "softmax", try! g.compile([y]), [x])
}

///|
#cfg(target="native")
test "two affine layers, GELU and a residual" (b : @bench.T) {
  guard @tensail.blas_backend != Portable else { return }
  for n in [64, 1024] {
    let x = bench_input(n, n)
    let w = bench_input(n, n).scale(1.0 / n.to_double().sqrt())
    let bias = try! w.select(0, 0)
    let name = "mlp\{n}"
    b.bench(name="\{name} eager", () => {
      b.keep(try! x.linear(w, bias~).gelu().linear(w, bias~).add(x))
    })
    let g = @tensail.Graph()
    let a = try! g.input(x.shape())
    let weight = try! g.input(w.shape())
    let v = try! g.input(bias.shape())
    let y = try! a.linear(weight, bias=v).gelu().linear(weight, bias=v).add(a)
    measure_graph(b, name, try! g.compile([y]), [x, w, bias])
  }
}

///|
#cfg(target="native")
test "global mean square" (b : @bench.T) {
  let x = bench_input(1024, 4096)
  b.bench(name="mean square eager", () => b.keep(try! x.square().mean()))
  let g = @tensail.Graph()
  let loss = try! g.input(x.shape()).square().mean()
  measure_graph(b, "mean square", try! g.compile([loss]), [x])
}

///|
#cfg(target="native")
test "residual layer normalization with affine weights" (b : @bench.T) {
  let x = bench_input(1024, 1024)
  let r = x.scale(0.5)
  let w = try! x.select(0, 0)
  let bias = try! x.select(0, 1)
  b.bench(name="norm eager", () => {
    b.keep(try! x.add(r).layer_norm([1024]).mul(w).add(bias))
  })
  let g = @tensail.Graph()
  let a = try! g.input(x.shape())
  let residual = try! g.input(r.shape())
  let scale = try! g.input(w.shape())
  let v = try! g.input(bias.shape())
  let y = try! a.add(residual).layer_norm([1024]).mul(scale).add(v)
  measure_graph(b, "norm", try! g.compile([y]), [x, r, w, bias])
}

///|
#cfg(target="native")
test "one full-batch GELU regression update including weight and bias gradients" (
  b : @bench.T,
) {
  guard @tensail.blas_backend != Portable else { return }
  let x = bench_input(1024, 512)
  let w = bench_input(512, 512).scale(1.0 / 512.0.sqrt())
  let bias = try! w.select(0, 0)
  let target = x.scale(-0.25)
  let rate = 0.01
  b.bench(name="update eager", () => {
    let weight = w.track()
    let offset = bias.track()
    let loss = try! x
      .linear(weight, bias=offset)
      .gelu()
      .sub(target)
      .square()
      .mean()
    let grads = try! loss.backward()
    b.keep([
      try! w.sub(grads.get(weight).scale(rate)),
      try! bias.sub(grads.get(offset).scale(rate)),
      loss.detach(),
    ])
  })
  let g = @tensail.Graph()
  let a = try! g.input(x.shape())
  let weight = try! g.input(w.shape())
  let offset = try! g.input(bias.shape())
  let y = try! g.input(target.shape())
  let loss = try! a.linear(weight, bias=offset).gelu().sub(y).square().mean()
  let grad = try! g.gradients(loss, [weight, offset])
  let next_w = try! weight.sub(grad[0].scale(rate))
  let next_b = try! offset.sub(grad[1].scale(rate))
  let p = try! g.compile([next_w, next_b, loss])
  let args = [x, w, bias, target]
  b.bench(name="update host plan", () => b.keep(try! p.run(args)))
  measure_graph(b, "update", p, args)
}

///|
#cfg(target="native")
test "sum columns for a bias gradient" (b : @bench.T) {
  for (rows, cols) in [(1024, 512), (4096, 1024)] {
    let x = bench_input(rows, cols)
    let name = "columns\{rows}x\{cols}"
    b.bench(name="\{name} eager", () => b.keep(try! x.sum(axis=0)))
    let g = @tensail.Graph()
    let y = try! g.input(x.shape()).sum(axis=0)
    let plan = try! g.compile([y])
    if @tensail.metal_metrics() is Some(_) {
      let inputs = [try! x.to_metal()]
      let p = try! plan.metal()
      b.keep(try! p.run(inputs))
      b.bench(name="\{name} resident", () => b.keep(try! p.run(inputs)))
    }
  }
}

///|
#cfg(target="native")
test "scaled dot product attention with short and long query blocks" (
  b : @bench.T,
) {
  guard @tensail.metal_metrics() is Some(_) else { return }
  for (batch, queries, keys) in [(8, 1, 2048), (8, 8, 1024), (4, 512, 512)] {
    let g = @tensail.Graph()
    let q = try! g.input([batch, queries, 64])
    let k = try! g.input([batch, keys, 64])
    let v = try! g.input([batch, keys, 64])
    let score = try! q.matmul(k, transpose_b=true).scale(0.125)
    let p = try! g.compile([score.softmax().matmul(v)])
    let args = p
      .input_shapes()
      .map(s => {
        try! @tensail.generate(s, i => (i % 29 - 14).to_double() * 0.0625).to_metal()
      })
    for fuse in [false, true] {
      let m = try! p.metal(fuse~)
      let t = p.metal_summary(fuse~)
      let name = "sdpa \{batch}x\{queries}x\{keys} fuse=\{fuse}"
      println("\{name} steps \{t.steps} scratch \{t.scratch_bytes}")
      b.keep(try! m.run(args))
      b.bench(name~, () => b.keep(try! m.run(args)))
    }
  }
}

///|
#cfg(target="native")
test "eight dependent affine blocks with tied weights" (b : @bench.T) {
  guard @tensail.blas_backend != Portable else { return }
  let x = bench_input(64, 64)
  let w = x.scale(0.0625)
  let v = try! x.select(0, 0)
  let g = @tensail.Graph()
  let a = try! g.input(x.shape())
  let weight = try! g.input(w.shape())
  let bias = try! g.input(v.shape())
  let y = try! a.linear(weight, bias~).tanh()
  let step = try! g.compile([y])
  let mut value = a
  for _ in 0..<8 {
    value = try! g.apply(step, [value, weight, bias])[0]
  }
  let packed = try! g.compile([value])
  b.bench(name="tied host", () => b.keep(try! packed.run([x, w, v])))
  guard @tensail.metal_metrics() is Some(_) else { return }
  let init = try! x.to_metal()
  let ws = try! w.to_metal()
  let bs = try! v.to_metal()
  let one = try! step.metal()
  let eight = try! packed.metal()
  b.keep(try! eight.run([init, ws, bs]))
  b.bench(name="tied separate submissions", () => {
    let mut current = init
    for _ in 0..<8 {
      current = try! one.run([current, ws, bs])[0]
    }
    b.keep(current)
  })
  b.bench(name="tied one submission", () => {
    b.keep(try! eight.run([init, ws, bs]))
  })
}
