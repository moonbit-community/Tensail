///|
#cfg(target="native")
test "warm shape lookup and first capture on a small affine block" (
  b : @bench.T,
) {
  let xs = [bench_input(8, 32), bench_input(16, 32)]
  let dynamic = try! @tensail.DynamicPlan::capture(
    [[Symbol("N"), Fixed(32)], [Fixed(16), Fixed(32)]],
    args => [args[0].linear(args[1]).silu()],
  )
  let fixed = try! dynamic.prepare(xs)
  b.bench(name="capture 8x32 -> 16 cold", () => {
    dynamic.clear_cache()
    b.keep(try! dynamic.prepare(xs))
  })
  b.bench(name="capture 8x32 -> 16 cached", () => {
    b.keep(try! dynamic.prepare(xs))
  })
  b.bench(name="forward 8x32 -> 16 fixed", () => b.keep(try! fixed.run(xs)))
  b.bench(name="forward 8x32 -> 16 dynamic", () => b.keep(try! dynamic.run(xs)))
}

///|
#cfg(target="native")
test "mixed precision conversions and resident products" (b : @bench.T) {
  let x = bench_input(1024, 1024)
  for (name, dtype) in [("f16", @tensail.F16), ("bf16", BF16)] {
    let low = x.cast(dtype)
    b.bench(name="host 1Mi values f32 to \{name}", () => b.keep(x.cast(dtype)))
    b.bench(name="host 1Mi values \{name} to f32", () => b.keep(low.cast(F32)))
  }
  guard @tensail.metal_metrics() is Some(_) else { return }
  let inputs = [try! x.to_metal(), try! x.to_metal()]
  let g = @tensail.Graph()
  let y = try! g.input(x.shape()).matmul(g.input(x.shape()), transpose_b=true)
  let base = try! g.compile([y])
  for
    (name, plan) in [
      ("f32", base),
      ("f16", try! base.autocast(F16)),
      ("bf16", try! base.autocast(BF16)),
    ] {
    let program = try! plan.metal()
    b.keep(try! program.run(inputs))
    b.keep(try! program.run(inputs))
    b.bench(name="Metal 1024x1024 \{name} including operand conversion", () => {
      b.keep(try! program.run(inputs))
    })
    if name != "f32" && @tensail.metal_compact_available() {
      bench_prepacked(b, "Metal 1024x1024 \{name} prepacked", plan, x, x)
    }
  }
}

///|
#cfg(target="native")
test "batched affine training with a shared BF16 weight" (b : @bench.T) {
  let x = try! bench_input(512, 256).reshape([16, 32, 256])
  let w = bench_input(256, 256)
  let bias = try! w.select(0, 0)
  let dy = x.scale(0.1)
  let forward = try! @tensail.capture([x, w, bias], xs => {
    [xs[0].linear(xs[1], bias=xs[2])]
  })
  let plan = try! forward.with_gradients([0, 1, 2], seed=true).autocast(BF16)
  let args = [x, w, bias, dy]
  b.bench(name="batched affine VJP host", () => b.keep(try! plan.run(args)))
  guard @tensail.metal_compact_available() else { return }
  let compiled = try! plan.metal(compact=[1])
  let formats = compiled.input_dtypes()
  let inputs = Array::makei(args.length(), i => {
    try! args[i].cast(formats[i]).to_metal()
  })
  let stats = compiled.summary()
  println(
    "affine VJP steps \{stats.steps}, intermediate bytes \{stats.intermediate_bytes}, scratch bytes \{stats.scratch_bytes}",
  )
  b.keep(try! compiled.run(inputs))
  b.keep(try! compiled.run(inputs))
  b.bench(name="batched affine VJP Metal resident", () => {
    b.keep(try! compiled.run(inputs))
  })
}

///|
#cfg(target="native")
fn bench_prepacked(
  b : @bench.T,
  name : String,
  plan : @tensail.Plan,
  x : @tensail.Tensor,
  w : @tensail.Tensor,
) -> Unit {
  let program = try! plan.metal(compact=[0, 1])
  let formats = program.input_dtypes()
  let inputs = [
    try! x.cast(formats[0]).to_metal(),
    try! w.cast(formats[1]).to_metal(),
  ]
  b.keep(try! program.run(inputs))
  b.keep(try! program.run(inputs))
  b.bench(name~, () => b.keep(try! program.run(inputs)))
}

///|
#cfg(target="native")
test "irregular BF16 resident products" (b : @bench.T) {
  guard @tensail.metal_compact_available() else { return }
  for
    (m, n, k) in [
      (1024, 1024, 1024),
      (1023, 1024, 1024),
      (1024, 1023, 1024),
      (1024, 1024, 1023),
      (1001, 995, 1019),
      (257, 768, 768),
      (63, 768, 768),
    ] {
    let x = bench_input(m, k)
    let w = bench_input(n, k)
    let g = @tensail.Graph()
    let y = try! g.input(x.shape()).matmul(g.input(w.shape()), transpose_b=true)
    let plan = try! g.compile([y]).autocast(BF16)
    bench_prepacked(b, "\{m}x\{n}x\{k}", plan, x, w)
  }
}

///|
#cfg(target="native")
test "cached attention decode" (b : @bench.T) {
  guard @tensail.metal_compact_available() else { return }
  for (m, n) in [(1, 2048), (8, 1024)] {
    let q = try! bench_input(8 * m, 64).reshape([8, m, 64])
    let k = try! bench_input(8 * n, 64).reshape([8, n, 64])
    let args = [q, k, k.flip(-2)]
    let graph = try! @tensail.capture(args, xs => {
      [
        xs[0]
        .scale(0.125)
        .matmul(xs[1].t())
        .causal_softmax(diagonal=n - m)
        .matmul(xs[2]),
      ]
    })
    for
      (name, p) in [
        ("f32", graph),
        ("f16", try! graph.autocast(F16)),
        ("bf16", try! graph.autocast(BF16)),
      ] {
      for fuse in [false, true] {
        let program = try! p.metal(fuse~, compact=[1, 2])
        let formats = program.input_dtypes()
        let data = Array::makei(3, i => try! args[i].cast(formats[i]).to_metal())
        let summary = program.summary()
        let label = "\{name} \{m}x\{n} fuse=\{fuse}"
        println(
          "\{label} steps \{summary.steps} scratch \{summary.scratch_bytes}",
        )
        b.keep(try! program.run(data))
        b.keep(try! program.run(data))
        b.bench(name=label, () => b.keep(try! program.run(data)))
      }
    }
  }
}
