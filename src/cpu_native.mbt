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

///|
#external
priv type VectorSymbol

///|
#borrow(name)
extern "c" fn vector_symbol(name : Bytes) -> VectorSymbol = "tensail_vector_symbol"

///|
#borrow(x, out)
extern "c" fn vector_f32(
  symbol : VectorSymbol,
  x : FixedArray[Float],
  out : FixedArray[Float],
  offset : Int32,
  n : Int32,
) -> Bool = "tensail_vector_f32"

///|
#borrow(x, out)
extern "c" fn vector_f64(
  symbol : VectorSymbol,
  x : FixedArray[Double],
  out : FixedArray[Double],
  offset : Int32,
  n : Int32,
) -> Bool = "tensail_vector_f64"

///|
fn vector_kernel(
  single : Bytes,
  double : Bytes,
  fallback : (Double) -> Double,
) -> VectorFn {
  if blas_backend != Accelerate {
    return x => x.map_raw(fallback)
  }
  let f32 = vector_symbol(single)
  let f64 = vector_symbol(double)
  x => {
    let n = x.numel()
    if !x.is_contiguous() || n == 0 {
      return x.map_raw(fallback)
    }
    let offset = x.layout.offset
    match x.buf {
      Singles(values) => {
        let out = raw_floats(n)
        if vector_f32(f32, values, out, offset, n) {
          return dense(Singles(out), x.layout.shape)
        }
      }
      Doubles(values) => {
        let out = raw_doubles(n)
        if vector_f64(f64, values, out, offset, n) {
          return dense(Doubles(out), x.layout.shape)
        }
      }
    }
    x.map_raw(fallback)
  }
}

///|
#borrow(data, pivots)
extern "c" fn native_lu(
  data : FixedArray[Double],
  offset : Int32,
  n : Int32,
  pivots : FixedArray[Int32],
  start : Int32,
) -> Int32 = "tensail_getrf"

///|
#borrow(data)
extern "c" fn native_cholesky(
  data : FixedArray[Double],
  offset : Int32,
  n : Int32,
) -> Int32 = "tensail_potrf"

///|
#borrow(data, rhs)
extern "c" fn native_triangular(
  data : FixedArray[Double],
  offset : Int32,
  n : Int32,
  rhs : FixedArray[Double],
  start : Int32,
  cols : Int32,
  upper : Bool,
  transpose : Bool,
  unit : Bool,
) -> Bool = "tensail_trsm"

///|
extern "c" fn metal_threshold() -> Int32 = "tensail_metal_threshold"

///|
extern "c" fn metal_count(fallback : Bool) -> Int64 = "tensail_metal_count"

///|
/// MoonBit's own raw numeric arrays have normal runtime ownership. Only
/// fully overwriting kernels may use them. They contain no reference slots.
extern "c" fn raw_floats(length : Int32) -> FixedArray[Float] = "moonbit_make_float_array_raw"

///|
extern "c" fn raw_doubles(length : Int32) -> FixedArray[Double] = "moonbit_make_double_array_raw"
