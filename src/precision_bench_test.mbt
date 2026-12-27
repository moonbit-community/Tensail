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
      let packed = try! plan.metal(compact=[0, 1])
      let format = packed.input_dtypes()[0]
      let data = x.cast(format)
      let args = [try! data.to_metal(), try! data.to_metal()]
      b.keep(try! packed.run(args))
      b.keep(try! packed.run(args))
      b.bench(name="Metal 1024x1024 \{name} prepacked", () => {
        b.keep(try! packed.run(args))
      })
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
