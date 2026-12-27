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

///|
test "training kernels" (b : @bench.T) {
  let x = bench_input(256, 256)
  b.bench(name="f32 norm 65536", () => b.keep(x.norm_value()))
  b.bench(name="f32 finite 65536", () => b.keep(x.all_finite()))
  b.bench(name="f32 softmax 256x256", () => b.keep(try! x.softmax()))
  b.bench(name="f32 layer norm 256x256", () => b.keep(try! x.layer_norm([256])))
  let actions = bench_input(64, 2).track()
  let seed = bench_input(64, 2)
  b.bench(name="log softmax + backward 64x2", () => {
    b.keep(try! actions.log_softmax().backward(seed~))
  })
  let input = try! x.reshape([4, 4, 64, 64])
  let w = try! bench_input(32, 36).reshape([32, 4, 3, 3])
  b.bench(name="conv2d 4x4x64x64 32x4x3x3", () => b.keep(try! input.conv2d(w)))
}

///|
test "dense linear algebra" (b : @bench.T) {
  let x = bench_input(128, 128, dtype=F64)
  let a = try! x.matmul(x.t()).add(@tensail.eye(128, dtype=F64))
  let rhs = bench_input(128, 8, dtype=F64)
  b.bench(name="f64 solve 128x128 8 rhs", () => b.keep(try! a.solve(rhs)))
  b.bench(name="f64 Cholesky 128x128", () => b.keep(try! a.cholesky()))
}

///|
test "smooth activations" (b : @bench.T) {
  let x = bench_input(256, 256)
  let tracked = x.track()
  b.bench(name="sigmoid 65536", () => b.keep(x.sigmoid()))
  b.bench(name="silu 65536", () => b.keep(x.silu()))
  b.bench(name="gelu 65536", () => b.keep(x.gelu()))
  b.bench(name="gelu + backward 65536", () => {
    b.keep(try! tracked.gelu().backward(seed=x))
  })
}
