///|
/// LAPACK-compatible partial pivoting, including one-based pivots. Eliminate
/// down a column at a time so the innermost loop visits adjacent entries.
fn lu_factor(
  a : FixedArray[Double],
  offset : Int32,
  n : Int32,
  pivots : FixedArray[Int32],
  start : Int32,
) -> Int32 {
  let status = native_lu(a, offset, n, pivots, start)
  if status != -1 {
    return status
  }
  for k in 0..<n {
    let column = offset + k * n
    let mut pivot = k
    for i in (k + 1)..<n {
      if a[column + i].abs() > a[column + pivot].abs() {
        pivot = i
      }
    }
    pivots[start + k] = pivot + 1
    if pivot != k {
      for j in 0..<n {
        let base = offset + j * n
        a.swap(base + k, base + pivot)
      }
    }
    let diagonal = a[column + k]
    if diagonal == 0.0 {
      return k + 1
    }
    for i in (k + 1)..<n {
      a[column + i] /= diagonal
    }
    for j in (k + 1)..<n {
      let base = offset + j * n
      let scale = a[base + k]
      for i in (k + 1)..<n {
        a[base + i] -= a[column + i] * scale
      }
    }
  }
  0
}

///|
fn cholesky_lower(a : FixedArray[Double], offset : Int32, n : Int32) -> Int32 {
  let status = native_cholesky(a, offset, n)
  if status != -1 {
    return status
  }
  for j in 0..<n {
    let column = offset + j * n
    for i in j..<n {
      let mut value = a[column + i]
      for k in 0..<j {
        let base = offset + k * n
        value -= a[base + i] * a[base + j]
      }
      if i == j {
        if !(value > 0) {
          return j + 1
        }
        a[column + j] = value.sqrt()
      } else {
        a[column + i] = value / a[column + j]
      }
    }
  }
  0
}

///|
/// Forward or backward substitution in place on a fresh RHS workspace.
/// Transposing reverses the dependency order and exchanges the strides.
fn triangular_solve(
  a : FixedArray[Double],
  offset : Int32,
  n : Int32,
  b : FixedArray[Double],
  start : Int32,
  cols : Int32,
  upper : Bool,
  transpose : Bool,
  unit : Bool,
) -> Unit {
  if native_triangular(a, offset, n, b, start, cols, upper, transpose, unit) {
    return
  }
  let backward = upper != transpose
  let row = if transpose { n } else { 1 }
  let col = if transpose { 1 } else { n }
  for j in 0..<cols {
    let rhs = start + j * n
    for step in 0..<n {
      let i = if backward { n - 1 - step } else { step }
      let base = offset + i * row
      let begin = if backward { i + 1 } else { 0 }
      let end = if backward { n } else { i }
      let mut v = b[rhs + i]
      for k in begin..<end {
        v -= a[base + k * col] * b[rhs + k]
      }
      b[rhs + i] = if unit { v } else { v / a[base + i * col] }
    }
  }
}

///|
/// Apply the row swaps to each right-hand side. The adjoint undoes them.
fn apply_pivots(
  pivots : FixedArray[Int32],
  index : Int32,
  n : Int32,
  b : FixedArray[Double],
  start : Int32,
  cols : Int32,
  reverse : Bool,
) -> Unit {
  for j in 0..<cols {
    let rhs = start + j * n
    for step in 0..<n {
      let i = if reverse { n - 1 - step } else { step }
      let pivot = pivots[index + i] - 1
      if pivot != i {
        b.swap(rhs + i, rhs + pivot)
      }
    }
  }
}
