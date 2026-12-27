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

///|
fn native_lu(
  _data : FixedArray[Double],
  _offset : Int32,
  _n : Int32,
  _pivots : FixedArray[Int32],
  _start : Int32,
) -> Int32 {
  -1
}

///|
fn native_cholesky(
  _data : FixedArray[Double],
  _offset : Int32,
  _n : Int32,
) -> Int32 {
  -1
}

///|
fn native_triangular(
  _data : FixedArray[Double],
  _offset : Int32,
  _n : Int32,
  _rhs : FixedArray[Double],
  _start : Int32,
  _cols : Int32,
  _upper : Bool,
  _transpose : Bool,
  _unit : Bool,
) -> Bool {
  false
}

///|
fn metal_threshold() -> Int32 {
  0
}

///|
fn metal_count(_fallback : Bool) -> Int64 {
  0L
}

///|
fn raw_floats(length : Int32) -> FixedArray[Float] {
  FixedArray::make(length, 0.0F)
}

///|
fn raw_doubles(length : Int32) -> FixedArray[Double] {
  FixedArray::make(length, 0.0)
}

///|
let metal_driver : MetalDriver? = None

///|
fn tiled_vector(
  _symbols : (Bytes, Bytes),
  _op : Smooth,
  fallback : VectorFn,
) -> VectorFn {
  fallback
}

///|
fn native_pack_half(
  _x : FixedArray[Float],
  _y : FixedArray[UInt16],
  _src : Int32,
  _dst : Int32,
  _n : Int32,
) -> Bool {
  false
}

///|
fn native_unpack_half(
  _x : FixedArray[UInt16],
  _y : FixedArray[Float],
  _src : Int32,
  _dst : Int32,
  _n : Int32,
) -> Bool {
  false
}

///|
fn native_round_half(
  _x : FixedArray[Float],
  _y : FixedArray[Float],
  _src : Int32,
  _n : Int32,
) -> Bool {
  false
}
