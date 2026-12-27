///|
/// Runtime matrix multiplication implementation.
#derive(Debug, Eq)
pub(all) enum BlasBackend {
  Accelerate
  OpenBLAS
  Portable
}

///|
/// Same call boundary for every backend. Offsets and leading dimensions are
/// in elements. Input matrices may alias. Portable GEMM adds to zeroed
/// storage, while BLAS and Metal overwrite every output element.
type Gemm[T] = (
  FixedArray[T],
  FixedArray[T],
  FixedArray[T],
  Int32,
  Int32,
  Int32,
  Int32,
  Int32,
  Int32,
  Int32,
  Int32,
  Bool,
  Bool,
) -> Unit

///|
fn[T : Real] portable_gemm(
  a : FixedArray[T],
  b : FixedArray[T],
  c : FixedArray[T],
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
) -> Unit {
  let row = if ta { 1 } else { lda }
  let col = if ta { lda } else { 1 }
  if tb && (m < 4 || n == 1) {
    // With the right operand transposed both dot-product inputs usually
    // have unit stride. Widen the accumulator to limit rounding error.
    for i in 0..<m {
      for j in 0..<n {
        let mut sum = 0.0
        let x = ao + i * row
        let y = bo + j * ldb
        for p in 0..<k {
          sum += a[x + p * col].widen() * b[y + p].widen()
        }
        c[co + i * n + j] = T::narrow(sum)
      }
    }
  } else {
    // Reuse a panel of B while streaming contiguous output rows. For
    // transposed input the scratch panel is bounded by 32 rows, even when
    // k is large. Matrix::start and the BLAS layout checks bound each run.
    let panel = if tb {
      FixedArray::make(k.min(32) * n, T::narrow(0.0))
    } else {
      b
    }
    let rhs = panel.mut_view()
    let out = c.mut_view()
    let pitch = if tb { n } else { ldb }
    for kk = 0; kk < k; kk = kk + (k - kk).min(32) {
      let stop = (k - kk).min(32)
      if tb {
        for j in 0..<n {
          for p in 0..<stop {
            panel[p * n + j] = b[bo + j * ldb + kk + p]
          }
        }
      }
      let base = if tb { 0 } else { bo + kk * ldb }
      for i in 0..<m {
        let dest = co + i * n
        let start = ao + i * row + kk * col
        for p in 0..<stop {
          let x = a[start + p * col]
          let y = base + p * pitch
          for j in 0..<n {
            out.unsafe_set(
              dest + j,
              out.unsafe_get(dest + j) + x * rhs.unsafe_get(y + j),
            )
          }
        }
      }
    }
  }
}

///|
priv struct Matrix {
  buf : Buffer
  leading : Int32
  transposed : Bool
  offset : Int32
  batch : Layout?
}

///|
/// A positive leading dimension admits submatrices of a wider allocation.
/// Pack only when neither orientation satisfies the row-major BLAS contract.
fn Tensor::matrix(
  self : Tensor,
  batch : Array[Int32],
) -> Matrix raise TensorError {
  let r = self.rank() - 2
  let steps = self.layout.strides
  let rows = self.layout.shape[r]
  let cols = self.layout.shape[r + 1]
  let (leading, transposed) = if self.is_contiguous() {
    (cols, false)
  } else if steps[r + 1] == 1 && steps[r] >= cols {
    (steps[r], false)
  } else if steps[r] == 1 && steps[r + 1] >= rows {
    (steps[r + 1], true)
  } else {
    return self.contiguous().matrix(batch)
  }
  let batches = if r == 0 {
    None
  } else {
    let grid = Layout::view(
      self.layout.shape[:r].to_owned(),
      steps[:r].to_owned(),
      self.layout.offset,
    )
    Some(grid.expand(batch))
  }
  {
    buf: self.buf,
    leading,
    transposed,
    offset: self.layout.offset,
    batch: batches,
  }
}

///|
fn Matrix::start(self : Matrix, index : Int32) -> Int32 {
  match self.batch {
    None => self.offset
    Some(grid) => grid.position(index)
  }
}

///|
priv struct GemmShape {
  m : Int32
  n : Int32
  k : Int32
  ta : Bool
  tb : Bool
  batch : Array[Int32]
  output : Array[Int32]
}

///|
/// A vector is a single row on the left, a single column on the right.
/// The promoted axes are absent from the public result.
fn gemm_shape(
  a : Array[Int32],
  b : Array[Int32],
  ta : Bool,
  tb : Bool,
) -> GemmShape raise TensorError {
  let x = a.length() - 2
  let y = b.length() - 2
  guard x >= -1 && y >= -1 else {
    raise ShapeError("matmul requires vectors or matrices")
  }
  guard (x >= 0 || !ta) && (y >= 0 || !tb) else {
    raise ShapeError("cannot transpose a vector operand")
  }
  let m = if x < 0 { 1 } else if ta { a[x + 1] } else { a[x] }
  let k = if ta { a[x] } else { a[x + 1] }
  let inner = if tb || y < 0 { b[y + 1] } else { b[y] }
  let n = if y < 0 { 1 } else if tb { b[y] } else { b[y + 1] }
  guard k == inner else {
    raise ShapeError("matmul inner dimensions differ, \{k} and \{inner}")
  }
  let batch = if x <= 0 && y <= 0 {
    []
  } else {
    broadcast_shape(a[:x.max(0)], b[:y.max(0)])
  }
  let output = batch.copy()
  if x >= 0 {
    output.push(m)
  }
  if y >= 0 {
    output.push(n)
  }
  ignore(checked_numel(output))
  { m, n, k, ta, tb, batch, output, }
}

///|
/// Both arguments have at least two axes and matching dtypes. New result
/// buffers are always disjoint from the inputs and never overlap across batches.
fn matrix_product(x : Tensor, y : Tensor) -> Tensor raise TensorError {
  if x.buf is Compact(_, _) {
    // Matmul attaches its own parents. Widen once per logical operand,
    // accumulating the entire contraction before narrowing its output.
    return matrix_product(x.detach().cast(F32), y.detach().cast(F32)).cast(
      x.dtype(),
    )
  }
  let { m, n, k, batch, output: shape, .. } = gemm_shape(
    x.layout.shape,
    y.layout.shape,
    false,
    false,
  )
  let len = product(shape)
  if len == 0 || k == 0 {
    return zeros(shape, dtype=x.dtype())
  }
  // GEMM with beta=0 overwrites the whole matrix. The portable kernel
  // accumulates into the destination and therefore still needs zeros.
  let out = if blas_backend == Portable {
    Buffer::filled(len, 0.0, x.dtype())
  } else if x.dtype() == F32 {
    Singles(raw_floats(len))
  } else {
    Doubles(raw_doubles(len))
  }
  let a = x.matrix(batch)
  let b = y.matrix(batch)
  let count = product(batch)
  for i in 0..<count {
    let ao = a.start(i)
    let bo = b.start(i)
    let co = i * m * n
    match (a.buf, b.buf, out) {
      (Singles(lhs), Singles(rhs), Singles(dst)) =>
        sgemm(
          lhs,
          rhs,
          dst,
          ao,
          bo,
          co,
          m,
          n,
          k,
          a.leading,
          b.leading,
          a.transposed,
          b.transposed,
        )
      (Doubles(lhs), Doubles(rhs), Doubles(dst)) =>
        dgemm(
          lhs,
          rhs,
          dst,
          ao,
          bo,
          co,
          m,
          n,
          k,
          a.leading,
          b.leading,
          a.transposed,
          b.transposed,
        )
      _ => raise DTypeError("matmul requires matching dtypes")
    }
  }
  dense(out, shape)
}

///|
/// Process-wide counts for the optional synchronous Metal Float32 GEMM.
/// The threshold applies to each of M, N and K. Counts are per matrix.
#derive(Debug, Eq)
pub struct MetalStats {
  min_dim : Int32
  completed : Int64
  fallbacks : Int64
}

///|
/// None unless a compatible Metal library and device were enabled at startup.
/// Failed GPU commands are retried on the CPU and counted as fallbacks.
pub fn metal_stats() -> MetalStats? {
  if blas_backend != Accelerate {
    return None
  }
  let min_dim = metal_threshold()
  if min_dim > 0 {
    Some({
      min_dim,
      completed: metal_count(false),
      fallbacks: metal_count(true),
    })
  } else {
    None
  }
}
