///|
/// NumPy-style matrix multiplication. Vectors are promoted for the product,
/// then their temporary axes are removed. Leading batch axes broadcast.
pub fn Tensor::matmul(
  self : Tensor,
  other : Tensor,
) -> Tensor raise TensorError {
  if recording.val is Some(r) {
    let expr = r.require(self).matmul(r.require(other))
    return recorded(r.eager(() => self.matmul(other)), expr)
  }
  check_dtype(self, other)
  let a = self.rank()
  let b = other.rank()
  guard a != 0 && b != 0 else {
    raise ShapeError("matmul requires vectors or matrices")
  }
  if a == 1 {
    let out = self.unsqueeze(0).matmul(other)
    return out.squeeze(axis=if b == 1 { -1 } else { -2 })
  }
  if b == 1 {
    return self.matmul(other.unsqueeze(1)).squeeze(axis=-1)
  }
  // A shared right operand and a dense left side can be one larger GEMM.
  // This also makes the weight gradient a single product, with no batch sum.
  if a > 2 && b == 2 && self.is_contiguous() {
    let shape = self.shape()
    shape[a - 1] = other.layout.shape[1]
    ignore(checked_numel(shape))
    return self.flatten(end=-2).matmul(other).reshape(shape)
  }
  let result = matrix_product(self, other)
  if !self.requires_grad() && !other.requires_grad() {
    return result
  }
  let edges : Array[Edge] = []
  if self.node is Some(parent) {
    let rhs = other.detach()
    let target = self.layout.shape
    edges.push({ parent, pullback: g => g.matmul(rhs.t()).sum_to(target), })
  }
  if other.node is Some(parent) {
    let lhs = self.detach()
    let target = other.layout.shape
    edges.push({ parent, pullback: g => lhs.t().matmul(g).sum_to(target), })
  }
  result.with_edges(edges)
}

///|
fn[T : Real] add_bias(
  data : FixedArray[T],
  bias : FixedArray[T],
  offset : Int32,
  n : Int32,
) -> Unit {
  if n == 0 {
    return
  }
  for base = 0; base < data.length(); base = base + n {
    for j in 0..<n {
      data[base + j] += bias[offset + j]
    }
  }
}

///|
fn linear_width(
  input : Array[Int32],
  weight : Array[Int32],
  bias : Array[Int32]?,
) -> Int32 raise TensorError {
  guard !input.is_empty() && weight.length() == 2 else {
    raise ShapeError("linear expects [..., in] and [out, in]")
  }
  let n = weight[0]
  if bias is Some(shape) && (shape.length() != 1 || shape[0] != n) {
    raise ShapeError("linear bias must have shape [\{n}]")
  }
  n
}

///|
/// Dense affine layer over the last dimension. Weight shape is [out, in].
/// Bias is a vector of length out. The bias pass writes into the fresh product.
pub fn Tensor::linear(
  self : Tensor,
  weight : Tensor,
  bias? : Tensor,
) -> Tensor raise TensorError {
  if recording.val is Some(r) {
    let b = bias.map(t => r.require(t))
    let expr = r.require(self).linear(r.require(weight), bias?=b)
    return recorded(r.eager(() => self.linear(weight, bias?)), expr)
  }
  check_dtype(self, weight)
  if bias is Some(b) {
    check_dtype(self, b)
  }
  let n = linear_width(
    self.layout.shape,
    weight.layout.shape,
    bias.map(b => b.layout.shape),
  )
  if self.buf is Compact(_, _) {
    return self
      .cast(F32)
      .linear(weight.cast(F32), bias?=bias.map(b => b.cast(F32)))
      .cast(self.dtype())
  }
  if self.rank() != 2 {
    let shape = self.shape()
    let last = shape.length() - 1
    let rows = product(shape[:last])
    let x = self.reshape([rows, shape[last]])
    shape[last] = n
    ignore(checked_numel(shape))
    return x.linear(weight, bias?).reshape(shape)
  }
  let result = matrix_product(self, weight.detach().t())
  if bias is Some(b) {
    let bias = b.contiguous()
    let offset = bias.layout.offset
    match (result.buf, bias.buf) {
      (Singles(data), Singles(values)) => add_bias(data, values, offset, n)
      (Doubles(data), Doubles(values)) => add_bias(data, values, offset, n)
      _ => raise DTypeError("linear requires matching bias precision")
    }
  }
  let edges : Array[Edge] = []
  if self.node is Some(parent) {
    let w = weight.detach()
    edges.push({ parent, pullback: g => g.matmul(w), })
  }
  if weight.node is Some(parent) {
    let x = self.detach()
    edges.push({ parent, pullback: g => g.t().matmul(x), })
  }
  if bias is Some(b) && b.node is Some(parent) {
    edges.push({ parent, pullback: g => g.sum(axis=0), })
  }
  result.with_edges(edges)
}
