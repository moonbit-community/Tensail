///|
/// Concatenate tensors along an existing axis. All other sizes must match.
pub fn cat(
  tensors : ArrayView[Tensor],
  axis~ : Int32 = 0,
) -> Tensor raise TensorError {
  guard !tensors.is_empty() else {
    raise ShapeError("cat requires at least one tensor")
  }
  let first = tensors[0]
  let i = axis_index(axis, first.rank())
  let shape = first.shape()
  shape[i] = 0
  for x in tensors {
    check_dtype(x, first)
    guard x.rank() == first.rank() else {
      raise ShapeError("cat requires equal ranks")
    }
    for j, size in x.layout.shape {
      if j == i {
        guard size <= @int.MAX_VALUE - shape[j] else {
          raise ShapeError("cat axis overflow")
        }
        shape[j] += size
      } else if size != shape[j] {
        raise ShapeError("cat input shapes differ at axis \{j}")
      }
    }
  }
  let out = allocate_filled(shape, 0.0, dtype=first.dtype())
  let edges : Array[Edge] = []
  let mut cursor = 0
  for x in tensors {
    let start = cursor
    let count = x.layout.shape[i]
    copy_into(x, out.buf, out.layout.slice(i, start, count, 1))
    if x.node is Some(parent) {
      edges.push({ parent, pullback: g => g.narrow(i, start, count), })
    }
    cursor += count
  }
  out.with_edges(edges)
}

///|
/// Stack tensors of equal shape along a new dimension.
pub fn stack(
  tensors : ArrayView[Tensor],
  axis~ : Int32 = 0,
) -> Tensor raise TensorError {
  guard !tensors.is_empty() else {
    raise ShapeError("stack requires at least one tensor")
  }
  let i = axis_index(axis, tensors[0].rank() + 1)
  let parts = Array::makei(tensors.length(), j => tensors[j].unsqueeze(i))
  cat(parts, axis=i)
}

///|
/// Split into consecutive views. Sizes must cover the entire axis.
pub fn Tensor::split(
  self : Tensor,
  sizes : ArrayView[Int32],
  axis~ : Int32 = 0,
) -> Array[Tensor] raise TensorError {
  let n = self.size(axis)
  let result = []
  let mut start = 0
  for count in sizes {
    result.push(self.narrow(axis, start, count))
    start += count
  }
  guard start == n else {
    raise ShapeError("split sizes must sum to the axis size")
  }
  result
}

///|
/// Remove an axis, returning one view per position.
pub fn Tensor::unbind(
  self : Tensor,
  axis~ : Int32 = 0,
) -> Array[Tensor] raise TensorError {
  Array::makei(self.size(axis), i => self.select(axis, i))
}
