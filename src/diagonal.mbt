///|
fn Layout::diagonal(
  self : Layout,
  a : Int32,
  b : Int32,
  shift : Int32,
) -> Layout {
  let rows = self.shape[a]
  let cols = self.shape[b]
  let height = if shift <= -rows || shift >= cols {
    0
  } else if shift >= 0 {
    rows.min(cols - shift)
  } else {
    (rows + shift).min(cols)
  }
  let mut offset = self.offset
  if height > 0 && self.len > 0 {
    if shift >= 0 {
      offset += shift * self.strides[b]
    } else {
      offset -= shift * self.strides[a]
    }
  }
  let shape = []
  let strides = []
  for i, d in self.shape {
    if i != a && i != b {
      shape.push(d)
      strides.push(self.strides[i])
    }
  }
  shape.push(height)
  strides.push(if height > 1 { self.strides[a] + self.strides[b] } else { 0 })
  Layout::view(shape, strides, offset)
}

///|
/// Remove two axes and append their diagonal as a strided view. A positive
/// offset starts above the main diagonal. Out-of-range diagonals are empty.
pub fn Tensor::diagonal(
  self : Tensor,
  offset~ : Int32 = 0,
  axis1~ : Int32 = -2,
  axis2~ : Int32 = -1,
) -> Tensor raise TensorError {
  let a = axis_index(axis1, self.rank())
  let b = axis_index(axis2, self.rank())
  guard a != b else { raise ShapeError("diagonal axes must differ") }
  let shape = self.layout.shape
  let result = self.as_view(self.layout.diagonal(a, b, offset))
  result.with_parent(self, g => {
    let grad = allocate_filled(shape, 0.0, dtype=g.dtype())
    copy_into(g, grad.buf, grad.layout.diagonal(a, b, offset))
    grad
  })
}

///|
/// Place vectors on a diagonal of new square matrices with zero elsewhere.
pub fn Tensor::diag_embed(
  self : Tensor,
  offset~ : Int32 = 0,
) -> Tensor raise TensorError {
  let n = self.size(-1).to_int64() + offset.to_int64().abs()
  guard n <= @int.MAX_VALUE.to_int64() else {
    raise ShapeError("diagonal offset is too large")
  }
  let a = self.rank() - 1
  let shape = self.layout.shape[:a].to_owned() + [n.to_int(), n.to_int()]
  let out = allocate_filled(shape, 0.0, dtype=self.dtype())
  copy_into(self, out.buf, out.layout.diagonal(a, a + 1, offset))
  out.with_parent(self, g => g.diagonal(offset~))
}

///|
/// Sum the main diagonal of each matrix.
pub fn Tensor::trace(self : Tensor) -> Tensor raise TensorError {
  self.diagonal().sum(axis=-1)
}

///|
/// Keep entries on and below the requested diagonal of each matrix.
pub fn Tensor::tril(
  self : Tensor,
  diagonal~ : Int32 = 0,
) -> Tensor raise TensorError {
  let mask = causal_mask(self.size(-2), self.size(-1), diagonal~)
  self.masked_fill(mask.invert(), 0)
}

///|
/// Keep entries on and above the requested diagonal of each matrix.
pub fn Tensor::triu(
  self : Tensor,
  diagonal~ : Int32 = 0,
) -> Tensor raise TensorError {
  let rows = self.size(-2)
  if diagonal <= -rows {
    return self
  }
  let mask = causal_mask(rows, self.size(-1), diagonal=diagonal - 1)
  self.masked_fill(mask, 0)
}
