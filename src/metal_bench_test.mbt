///|
/// Every timed GPU iteration waits for completion. Compile, first use and
/// the initial upload are deliberately outside the resident measurements.
#cfg(target="native")
fn measure_graph(
  b : @bench.T,
  name : String,
  plan : @tensail.Plan,
  args : Array[@tensail.Tensor],
) -> Unit {
  guard @tensail.metal_metrics() is Some(_) else { return }
  let inputs = args.map(t => try! t.to_metal())
  let eager_steps = try! plan.metal(fuse=false)
  let fused = try! plan.metal()
  // Bench::keep retains the last result until the following iteration.
  b.keep(try! fused.run(inputs))
  b.keep(try! eager_steps.run(inputs))
  let plain = plan.metal_summary(fuse=false)
  let opt = plan.metal_summary()
  println(
    "\{name} steps \{plain.steps} -> \{opt.steps}, scratch bytes \{plain.scratch_bytes} -> \{opt.scratch_bytes}",
  )
  let start = @tensail.metal_metrics().unwrap()
  b.bench(name="\{name} resident unfused", () => {
    b.keep(try! eager_steps.run(inputs))
  })
  b.bench(name="\{name} resident fused", () => b.keep(try! fused.run(inputs)))
  let stop = @tensail.metal_metrics().unwrap()
  println(
    "\{name} resident submissions \{stop.submissions - start.submissions}, allocations \{stop.allocations - start.allocations}, reuses \{stop.reuses - start.reuses}, uploaded \{stop.uploaded_bytes - start.uploaded_bytes}, downloaded \{stop.downloaded_bytes - start.downloaded_bytes}",
  )
  b.bench(name="\{name} fused round trip", () => {
    let upload = args.map(x => try! x.to_metal())
    b.keep(try! fused.run(upload)[0].download())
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
