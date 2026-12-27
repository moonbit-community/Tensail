///|
/// Includes result allocation, transfers and synchronization on the public
/// matmul path. Avoid timing the slow unaccelerated fallback at this size.
#cfg(target="native")
test "large f32 GEMM" (b : @bench.T) {
  if @tensail.blas_backend != Portable {
    let n = 4096
    let a = try! @tensail.generate([n, n], i => (i % 29 - 14).to_double() / 16.0)
    let x = try! a.t()
    b.bench(name="f32 4096x4096 transposed rhs", () => b.keep(try! a.matmul(x)))
    if @tensail.metal_stats() is Some(stats) {
      println(
        "Metal completed \{stats.completed}, CPU fallbacks \{stats.fallbacks}",
      )
    }
  }
}
