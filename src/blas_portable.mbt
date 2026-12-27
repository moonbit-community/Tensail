///|
/// The MoonBit kernel requires no external math library.
pub let blas_backend : BlasBackend = Portable

///|
let sgemm : Gemm[Float] = portable_gemm

///|
let dgemm : Gemm[Double] = portable_gemm
