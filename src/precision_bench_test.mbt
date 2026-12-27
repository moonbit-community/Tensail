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
  }
}
