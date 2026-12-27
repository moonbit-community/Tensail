///|
/// Return the lower factor L of a symmetric positive definite matrix A = L Lᵀ.
/// With upper=true return Lᵀ. The gradient is symmetric.
pub fn Tensor::cholesky(
  self : Tensor,
  upper~ : Bool = false,
) -> Tensor raise TensorError {
  let n = self.square_order()
  if n == 0 {
    return self
  }
  guard self.all_finite() else {
    raise LinearAlgebraError("nonfinite Cholesky input")
  }
  let data = self.columns()
  let dtype = self.dtype()
  let tolerance = if dtype == F64 { 1.0e-14 } else { 1.0e-6 }
  for batch in 0..<(self.numel() / (n * n)) {
    let base = batch * n * n
    for j in 0..<n {
      for i in 0..<j {
        let a = data[base + i * n + j]
        let b = data[base + j * n + i]
        guard (a - b).abs() <= tolerance * a.abs().max(b.abs()).max(1.0) else {
          raise LinearAlgebraError("nonsymmetric matrix in batch \{batch}")
        }
      }
    }
    let status = cholesky_lower(data, base, n)
    guard status == 0 else {
      raise LinearAlgebraError(
        "matrix in batch \{batch} is not positive definite at minor \{status}",
      )
    }
    for j in 0..<n {
      for i in 0..<j {
        data[base + j * n + i] = 0
      }
    }
  }
  guard finite_span(data, 0, data.length()) else {
    raise LinearAlgebraError("overflow during Cholesky factorization")
  }
  let lower = dense(Doubles(data), self.layout.shape).t()
  let result = lower
    .cast(dtype)
    .with_parent(self, g => {
      // Project Lᵀ dL onto its lower triangle and symmetrize, counting the
      // diagonal only once. Two triangular solves avoid forming L⁻¹.
      let lt = lower.t()
      let p = lt.matmul(g.cast(F64)).tril()
      let symmetric = p.add(p.tril(diagonal=-1).t()).scale(0.5)
      let system = lt.factor(Some((true, false)))
      let left = system.apply(symmetric, false)
      system.apply(left.t(), false).t().cast(dtype)
    })
  if upper {
    result.t()
  } else {
    result
  }
}

///|
/// Return (sign, log(abs(det(A)))) for each matrix. The sign is untracked.
/// A singular matrix yields (0, -∞) and cannot be differentiated here.
pub fn Tensor::slogdet(self : Tensor) -> (Tensor, Tensor) raise TensorError {
  let system = self.factor(None, allow_singular=true)
  guard system.factors is Pivoted(pivots) else {
    raise LinearAlgebraError("determinant requires LU factors")
  }
  let n = system.n
  let batch = system.batch.shape
  let dtype = self.dtype()
  let sign = allocate_filled(batch, 1.0, dtype~)
  let logs = allocate_filled(batch, 0.0, dtype~)
  let mut singular = false
  for i in 0..<system.batch.len {
    let mut parity = 1.0
    let mut sum = 0.0
    for j in 0..<n {
      let value = system.data[i * n * n + j * n + j]
      if value == 0 {
        parity = 0.0
        sum = @double.neg_infinity
        singular = true
        break
      }
      if (pivots[i * n + j] != j + 1) != (value < 0.0) {
        parity = -parity
      }
      sum += @math.ln(value.abs())
    }
    sign.buf.write(i, parity)
    logs.buf.write(i, sum)
  }
  let logabs = logs.with_parent(self, g => {
    guard !singular else {
      raise GradientError("a singular log determinant has no finite derivative")
    }
    let inverse_t = system.apply(eye(n, dtype~), true)
    inverse_t.mul(g.reshape(batch + [1, 1]))
  })
  (sign, logabs)
}

///|
/// Batched determinant. Prefer slogdet for extreme magnitudes. The backward
/// pass uses the inverse and requires nonsingular matrices.
pub fn Tensor::det(self : Tensor) -> Tensor raise TensorError {
  let (sign, logabs) = self.slogdet()
  sign.mul(logabs.exp())
}
