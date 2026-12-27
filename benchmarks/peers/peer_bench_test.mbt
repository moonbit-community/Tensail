///|
/// Exact binary fractions make the dot products exactly representable even
/// in Float32 for the tested lengths. All outputs must agree elementwise.
test "dense matrix products" (b : @bench.T) {
  for n in [64, 256] {
    let data = Array::makei(n * n, i => (i % 31 - 15).to_double() / 16)
    let rhs = Array::makei(n * n, i => (i % 27 - 13).to_double() / 16)
    let a = try! @ts.tensor(data, [n, n])
    let t = try! @ts.tensor(rhs, [n, n])
    let w = try! @torch.Tensor::from_data(data, [n, n])
    let d = try! @torch.Tensor::from_data(rhs, [n, n])
    let v = try! @vec.from_doubles(data, [n, n], dtype=F32)
    let u = try! @vec.from_doubles(rhs, [n, n], dtype=F32)
    let ctx = @graph.Ctx::new()
    let x = try! ctx.input(
      @tensor.Tensor::from_f32(ne=[n, n], data=a.to_floats()),
    )
    // ggml's mul_mat stores rows of the right operand. Prepare them once.
    let y = try! ctx.input(
      @tensor.Tensor::from_f32(ne=[n, n], data=t.t().to_floats()),
    )
    let result = try! ctx.mul_mat(y, x)
    ignore(ctx.output(result))
    let graph = ctx.graph()
    let sched = try! @sched.Sched::fresh(backends=[@cpu.cpu])
    ignore(try! sched.reserve(graph~))
    try! sched.compute(graph~)
    let expected = try! a.matmul(t)
    guard (try! @ops.matmul(w, d)).data == expected.to_array() else {
      abort("torch.mbt mismatch")
    }
    guard (try! @vec.matmul(v, u).to_doubles()) == expected.to_array() else {
      abort("moonvec mismatch")
    }
    guard (try! result.to_f32()) == expected.to_floats() else {
      abort("moonggml mismatch")
    }
    let backend = match @ts.blas_backend {
      Accelerate => "Accelerate"
      OpenBLAS => "OpenBLAS"
      Portable => "Portable"
    }
    b.bench(name="Tensail \{backend} \{n}", () => b.keep(try! a.matmul(t)))
    b.bench(name="torch.mbt \{n}", () => b.keep(try! @ops.matmul(w, d)))
    b.bench(name="moonvec \{n}", () => b.keep(try! @vec.matmul(v, u)))
    b.bench(name="moonggml reserved \{n}", () => {
      try! sched.compute(graph~)
      b.keep(result)
    })
  }
}
