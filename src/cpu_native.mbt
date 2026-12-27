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
    if !x.layout.contiguous || n == 0 {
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
      Compact(_, _) => ()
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

///|
/// Use a bounded vector workspace. The output is private until every tile
/// has been postprocessed. The vForce source and destination never overlap.
#inline
fn[T : Real] transform_tiles(
  data : FixedArray[T],
  start : Int32,
  n : Int32,
  op : Smooth,
  transform : (FixedArray[T], FixedArray[T], Int32, Int32) -> Bool,
) -> FixedArray[T]? {
  let size = n.min(CPU_TILE_ELEMENTS)
  let is_gelu = op.gaussian()
  let out = T::unsafe_output(n)
  let scratch = T::unsafe_output(size)
  let src = data.mut_view()
  let work = scratch.mut_view()
  let dst = out.mut_view()
  for base = 0; base < n; base = base + (n - base).min(size) {
    let count = (n - base).min(size)
    for j in 0..<count {
      let x = src.unsafe_get(start + base + j).widen()
      dst.unsafe_set(
        base + j,
        T::narrow(if is_gelu { gelu_arg(x) } else { -x.abs() }),
      )
    }
    guard transform(out, scratch, base, count) else { return None }
    for j in 0..<count {
      let x = src.unsafe_get(start + base + j).widen()
      let y = work.unsafe_get(j).widen()
      dst.unsafe_set(base + j, T::narrow(op.finish(x, y)))
    }
  }
  Some(out)
}

///|
#inline
fn tiled_vector(
  symbols : (Bytes, Bytes),
  op : Smooth,
  fallback : VectorFn,
) -> VectorFn {
  if blas_backend != Accelerate {
    return fallback
  }
  let single = vector_symbol(symbols.0)
  let double = vector_symbol(symbols.1)
  x => {
    let n = x.numel()
    if !x.layout.contiguous || n < 64 {
      return fallback(x)
    }
    let start = x.layout.offset
    let result = match x.buf {
      Singles(values) =>
        transform_tiles(values, start, n, op, (a, b, i, k) => {
          vector_f32(single, a, b, i, k)
        }).map(v => Singles(v))
      Doubles(values) =>
        transform_tiles(values, start, n, op, (a, b, i, k) => {
          vector_f64(double, a, b, i, k)
        }).map(v => Doubles(v))
      Compact(_, _) => None
    }
    match result {
      None => fallback(x)
      Some(data) => dense(data, x.layout.shape)
    }
  }
}

///|
#borrow(x, y)
extern "c" fn native_pack_half(
  x : FixedArray[Float],
  y : FixedArray[UInt16],
  src : Int32,
  dst : Int32,
  n : Int32,
) -> Bool = "tensail_pack_half"

///|
#borrow(x, y)
extern "c" fn native_unpack_half(
  x : FixedArray[UInt16],
  y : FixedArray[Float],
  src : Int32,
  dst : Int32,
  n : Int32,
) -> Bool = "tensail_unpack_half"

///|
#borrow(x, y)
extern "c" fn native_round_half(
  x : FixedArray[Float],
  y : FixedArray[Float],
  src : Int32,
  n : Int32,
) -> Bool = "tensail_round_half"
