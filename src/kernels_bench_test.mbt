///|
fn bench_input(
  rows : Int32,
  cols : Int32,
  dtype~ : @tensail.DType = F32,
) -> @tensail.Tensor {
  let values = Array::makei(rows * cols, i => (i % 31 - 15).to_double() / 16.0)
  try! @tensail.tensor(values, [rows, cols], dtype~)
}

///|
test "matrix products" (b : @bench.T) {
  for size in [64, 256, 512] {
    let a = bench_input(size, size)
    let w = bench_input(size, size)
    b.bench(name="f32 \{size}x\{size}", () => b.keep(try! a.matmul(w)))
    if size == 256 {
      let wt = try! w.t()
      b.bench(name="f32 \{size}x\{size} transposed rhs", () => {
        b.keep(try! a.matmul(wt))
      })
      let x = a.cast(F64)
      let y = w.cast(F64)
      b.bench(name="f64 \{size}x\{size}", () => b.keep(try! x.matmul(y)))
    }
  }
}

///|
test "memory and elementwise operations" (b : @bench.T) {
  let x = bench_input(256, 256)
  let y = bench_input(256, 256)
  let bias = try! y.select(0, 0)
  b.bench(name="transpose view", () => b.keep(try! x.t()))
  b.bench(name="pack transpose", () => b.keep(try! x.t().contiguous()))
  b.bench(name="f32 add 65536", () => b.keep(try! x.add(y)))
  b.bench(name="f32 row bias 65536", () => b.keep(try! x.add(bias)))
  b.bench(name="f32 sum columns", () => b.keep(try! x.sum(axis=0)))
  b.bench(name="f32 sum rows", () => b.keep(try! x.sum(axis=1)))
  b.bench(name="f32 scale 65536", () => b.keep(x.scale(0.125)))
}

///|
test "f32 activations and gradients" (b : @bench.T) {
  let x = bench_input(256, 256)
  b.bench(name="tanh 65536", () => b.keep(x.tanh()))
  b.bench(name="exp 65536", () => b.keep(x.exp()))
  b.bench(name="relu 65536", () => b.keep(x.relu()))
  let tracked = bench_input(64, 64).track()
  let grad = try! @tensail.ones([64, 64])
  b.bench(name="tanh + backward 4096", () => {
    b.keep(try! tracked.tanh().backward(seed=grad))
  })
}
