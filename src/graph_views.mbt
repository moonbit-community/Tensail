///|
/// Reorder axes. Consecutive permutations are composed during recording.
pub fn Expr::permute(
  self : Expr,
  axes : ArrayView[Int32],
) -> Expr raise TensorError {
  self.reorder(permutation(self.dims().length(), axes))
}

///|
fn Expr::reorder(self : Expr, order : Array[Int32]) -> Expr {
  let node = self.graph.nodes[self.id]
  if node.op is Permute(previous) {
    let x : Expr = { graph: self.graph, id: node.args[0], }
    return x.reorder(order.map(i => previous[i]))
  }
  for i, j in order {
    if i != j {
      return self.graph.record(
        Permute(order),
        [self.id],
        order.map(k => node.shape[k]),
      )
    }
  }
  self
}

///|
/// Exchange two axes, allowing negative indices.
pub fn Expr::transpose(
  self : Expr,
  a : Int32,
  b : Int32,
) -> Expr raise TensorError {
  let rank = self.dims().length()
  let order = Array::makei(rank, i => i)
  order.swap(axis_index(a, rank), axis_index(b, rank))
  self.reorder(order)
}

///|
/// Transpose the two innermost dimensions.
pub fn Expr::t(self : Expr) -> Expr raise TensorError {
  self.transpose(-2, -1)
}

///|
/// BLAS and Metal both support a transposition flag. Bypass the data
/// movement for this use even if another consumer needs the permuted value.
fn Expr::gemm_operand(self : Expr, transpose : Bool) -> (Expr, Bool) {
  let node = self.graph.nodes[self.id]
  guard node.op is Permute(axes) else { return (self, transpose) }
  let n = axes.length()
  guard n >= 2 && axes[n - 1] == n - 2 && axes[n - 2] == n - 1 else {
    return (self, transpose)
  }
  for i in 0..<(n - 2) {
    if axes[i] != i {
      return (self, transpose)
    }
  }
  ({ graph: self.graph, id: node.args[0], }, !transpose)
}

///|
/// Select a positive-step, half-open interval on one axis.
pub fn Expr::slice(
  self : Expr,
  axis : Int32,
  start : Int32,
  end : Int32,
  step~ : Int32 = 1,
) -> Expr raise TensorError {
  self.slice_view(slice_bounds(self.dims(), axis, start, end, step))
}

///|
fn Expr::slice_view(self : Expr, slice : AxisSlice) -> Expr {
  let shape = self.shape()
  shape[slice.axis] = slice.count
  self.graph.record(Slice(slice), [self.id], shape)
}
