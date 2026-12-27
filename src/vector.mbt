///|
/// Bind each accelerated routine to its portable implementation at startup.
type VectorFn = (Tensor) -> Tensor

///|
let exp_symbols : (Bytes, Bytes) = (b"vvexpf\x00", b"vvexp\x00")

///|
let vec_exp : VectorFn = vector_kernel(exp_symbols.0, exp_symbols.1, @math.exp)

///|
let vec_expm1 : VectorFn = vector_kernel(
  b"vvexpm1f\x00", b"vvexpm1\x00", @math.expm1,
)

///|
let vec_log : VectorFn = vector_kernel(b"vvlogf\x00", b"vvlog\x00", @math.ln)

///|
let vec_log1p : VectorFn = vector_kernel(
  b"vvlog1pf\x00", b"vvlog1p\x00", @math.ln_1p,
)

///|
let vec_sin : VectorFn = vector_kernel(b"vvsinf\x00", b"vvsin\x00", @math.sin)

///|
let vec_cos : VectorFn = vector_kernel(b"vvcosf\x00", b"vvcos\x00", @math.cos)

///|
let tanh_symbols : (Bytes, Bytes) = (b"vvtanhf\x00", b"vvtanh\x00")

///|
let vec_tanh : VectorFn = vector_kernel(
  tanh_symbols.0,
  tanh_symbols.1,
  @math.tanh,
)
