///|
priv enum Factors {
  Pivoted(FixedArray[Int32])
  Triangle(upper~ : Bool, unit~ : Bool)
}

///|
/// The factor workspace belongs to this system. Its batch strides index
/// matrices, not individual elements, so shared matrices factor just once.
priv struct System {
  data : FixedArray[Double]
  n : Int32
  batch : Layout
  factors : Factors
}

///|
fn Tensor::square_order(self : Tensor) -> Int32 raise TensorError {
  guard self.rank() >= 2 && self.size(-2) == self.size(-1) else {
    raise ShapeError("expected square matrices")
  }
  self.size(-1)
}

///|
/// Allocate fresh column-major Double matrices even for transposed input.
/// Solvers are allowed to overwrite the workspace, never the user's buffer.
fn Tensor::columns(self : Tensor) -> FixedArray[Double] raise TensorError {
  let source = self.detach().t()
  let data = FixedArray::make(source.numel(), 0.0)
  copy_into(source, Doubles(data), Layout::dense(source.layout.shape))
  data
}

///|
fn Tensor::factor(
  self : Tensor,
  triangle : (Bool, Bool)?,
  allow_singular~ : Bool = false,
) -> System raise TensorError {
  let n = self.square_order()
  let batch = Layout::dense(self.layout.shape[:self.rank() - 2].to_owned())
  guard self.all_finite() else {
    raise LinearAlgebraError("nonfinite coefficient matrix")
  }
  let data = self.columns()
  if triangle is Some((upper, unit)) {
    if !unit && n > 0 {
      for matrix in 0..<batch.len {
        for j in 0..<n {
          guard data[matrix * n * n + j * n + j] != 0.0 else {
            raise LinearAlgebraError(
              "singular triangular matrix in batch \{matrix}",
            )
          }
        }
      }
    }
    return { data, n, batch, factors: Triangle(upper~, unit~), }
  }
  let pivots = FixedArray::make(batch.len * n, 0)
  if n > 0 {
    for i in 0..<batch.len {
      let status = lu_factor(data, i * n * n, n, pivots, i * n)
      guard status == 0 || (allow_singular && status > 0) else {
        raise LinearAlgebraError("LU failed in batch \{i} at pivot \{status}")
      }
    }
  }
  guard finite_span(data, 0, data.length()) else {
    raise LinearAlgebraError("overflow during LU factorization")
  }
  { data, n, batch, factors: Pivoted(pivots), }
}

///|
fn System::apply(
  self : System,
  rhs : Tensor,
  transpose : Bool,
) -> Tensor raise TensorError {
  let n = self.n
  let r = rhs.rank() - 2
  guard r >= 0 && rhs.size(-2) == n else {
    raise ShapeError("right hand side must have shape [..., n, cols]")
  }
  let cols = rhs.size(-1)
  let batch = broadcast_shape(self.batch.shape, rhs.layout.shape[:r])
  let grid = self.batch.expand(batch)
  let shape = batch + [n, cols]
  let b = rhs.detach().broadcast_to(shape).columns()
  if b.length() == 0 {
    return dense(Doubles(b), shape).cast(rhs.dtype())
  }
  for i in 0..<grid.len {
    let index = grid.position(i)
    let offset = index * n * n
    let start = i * n * cols
    match self.factors {
      Triangle(upper~, unit~) =>
        triangular_solve(
          self.data,
          offset,
          n,
          b,
          start,
          cols,
          upper,
          transpose,
          unit,
        )
      Pivoted(pivots) =>
        // P A = L U. A transposed solve reverses the order and applies
        // Pᵀ only after the two triangular solves.
        if transpose {
          triangular_solve(
            self.data,
            offset,
            n,
            b,
            start,
            cols,
            true,
            true,
            false,
          )
          triangular_solve(
            self.data,
            offset,
            n,
            b,
            start,
            cols,
            false,
            true,
            true,
          )
          apply_pivots(pivots, index * n, n, b, start, cols, true)
        } else {
          apply_pivots(pivots, index * n, n, b, start, cols, false)
          triangular_solve(
            self.data,
            offset,
            n,
            b,
            start,
            cols,
            false,
            false,
            true,
          )
          triangular_solve(
            self.data,
            offset,
            n,
            b,
            start,
            cols,
            true,
            false,
            false,
          )
        }
    }
  }
  dense(Doubles(b), batch + [cols, n]).t().cast(rhs.dtype())
}

///|
fn Tensor::solve_system(
  self : Tensor,
  rhs : Tensor,
  triangle : (Bool, Bool)?,
) -> Tensor raise TensorError {
  check_dtype(self, rhs)
  let n = self.square_order()
  if rhs.rank() == 1 {
    return self.solve_system(rhs.unsqueeze(-1), triangle).squeeze(axis=-1)
  }
  guard rhs.rank() >= 2 && rhs.size(-2) == n else {
    raise ShapeError("right hand side must have shape [n] or [..., n, cols]")
  }
  let system = self.factor(triangle)
  let result = system.apply(rhs, false)
  if !self.requires_grad() && !rhs.requires_grad() {
    return result
  }
  // dX = A⁻¹ (dB - dA X). Route both edges through a single transposed
  // solve so shared inputs and repeated backward calls need no mutable cache.
  let edges : Array[Edge] = []
  if rhs.node is Some(parent) {
    let target = rhs.layout.shape
    edges.push({ parent, pullback: g => g.sum_to(target), })
  }
  if self.node is Some(parent) {
    let target = self.layout.shape
    edges.push({
      parent,
      pullback: g => {
        let grad = g.matmul(result.t()).neg().sum_to(target)
        match triangle {
          None => grad
          Some((true, unit)) => grad.triu(diagonal=if unit { 1 } else { 0 })
          Some((false, unit)) => grad.tril(diagonal=if unit { -1 } else { 0 })
        }
      },
    })
  }
  let residual = result.with_edges(edges)
  result.with_parent(residual, g => system.apply(g, true))
}

///|
/// Solve A X = B by partial-pivoted LU. A is [..., n, n] and B is [n] or
/// [..., n, cols]. Use a trailing singleton for batches of column vectors.
pub fn Tensor::solve(self : Tensor, rhs : Tensor) -> Tensor raise TensorError {
  self.solve_system(rhs, None)
}

///|
/// Solve a lower or upper triangular system. A unit diagonal is implicit
/// and receives no gradient. The unused triangle also has zero gradient.
pub fn Tensor::solve_triangular(
  self : Tensor,
  rhs : Tensor,
  upper~ : Bool = false,
  unit_diagonal~ : Bool = false,
) -> Tensor raise TensorError {
  self.solve_system(rhs, Some((upper, unit_diagonal)))
}

///|
/// Invert each square matrix. To multiply the inverse by B, prefer solve(B).
pub fn Tensor::inverse(self : Tensor) -> Tensor raise TensorError {
  self.solve(eye(self.square_order(), dtype=self.dtype()))
}
