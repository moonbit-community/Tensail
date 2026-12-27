///|
extern "c" fn init_blas() -> Int32 = "tensail_init_blas"

///|
/// Selected once per runtime. Set TENSAIL_BLAS=off before startup to opt out.
pub let blas_backend : BlasBackend = match init_blas() {
  1 => Accelerate
  2 => OpenBLAS
  _ => Portable
}

///|
#borrow(a, b, c)
extern "c" fn native_sgemm(
  a : FixedArray[Float],
  b : FixedArray[Float],
  c : FixedArray[Float],
  ao : Int32,
  bo : Int32,
  co : Int32,
  m : Int32,
  n : Int32,
  k : Int32,
  lda : Int32,
  ldb : Int32,
  ta : Bool,
  tb : Bool,
) -> Unit = "tensail_sgemm"

///|
#borrow(a, b, c)
extern "c" fn native_dgemm(
  a : FixedArray[Double],
  b : FixedArray[Double],
  c : FixedArray[Double],
  ao : Int32,
  bo : Int32,
  co : Int32,
  m : Int32,
  n : Int32,
  k : Int32,
  lda : Int32,
  ldb : Int32,
  ta : Bool,
  tb : Bool,
) -> Unit = "tensail_dgemm"

///|
let sgemm : Gemm[Float] = if blas_backend == Portable {
  portable_gemm
} else {
  native_sgemm
}

///|
let dgemm : Gemm[Double] = if blas_backend == Portable {
  portable_gemm
} else {
  native_dgemm
}
