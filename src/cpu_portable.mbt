///|
/// The MoonBit kernel requires no external math library.
pub let blas_backend : BlasBackend = Portable

///|
let sgemm : Gemm[Float] = portable_gemm

///|
let dgemm : Gemm[Double] = portable_gemm

///|
fn vector_kernel(
  _single : Bytes,
  _double : Bytes,
  f : (Double) -> Double,
) -> VectorFn {
  x => x.map_raw(f)
}
