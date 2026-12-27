///|
/// Integer coordinates are kept separate from floating values and the graph.
struct Indices {
  data : FixedArray[Int32]
  layout : Layout
}

///|
/// A tensor of exact Int32 indices. Bounds are checked by the consuming operation.
pub fn indices(
  data : ArrayView[Int32],
  shape : ArrayView[Int32],
) -> Indices raise TensorError {
  check_length(data.length(), shape)
  {
    data: FixedArray::from_array(data),
    layout: Layout::dense(shape.to_owned()),
  }
}

///|
/// Logical dimensions.
pub fn Indices::shape(self : Indices) -> Array[Int32] {
  self.layout.shape.copy()
}

///|
/// Number of logical indices.
pub fn Indices::numel(self : Indices) -> Int32 {
  self.layout.len
}

///|
/// Read an integer coordinate.
pub fn Indices::at(
  self : Indices,
  indices : ArrayView[Int32],
) -> Int32 raise TensorError {
  capture_forbidden("host read during capture (at)")
  self.data[self.layout.locate(indices)]
}

///|
/// Copy indices in logical order.
pub fn Indices::to_array(self : Indices) -> Array[Int32] {
  capture_barrier("host read during capture (to_array)")
  Array::makei(self.numel(), i => self.data[self.layout.position(i)])
}

///|
/// Reshape indices with optional -1 inference.
pub fn Indices::reshape(
  self : Indices,
  shape : ArrayView[Int32],
) -> Indices raise TensorError {
  let dims = inferred_shape(shape, self.numel())
  match self.layout.reshape_view(dims) {
    Some(layout) => { ..self, layout, }
    None =>
      {
        data: FixedArray::makei(self.numel(), i => {
          self.data[self.layout.position(i)]
        }),
        layout: Layout::dense(dims),
      }
  }
}

///|
/// Broadcast a grid of indices without materializing repetitions.
pub fn Indices::broadcast_to(
  self : Indices,
  shape : ArrayView[Int32],
) -> Indices raise TensorError {
  ignore(checked_numel(shape))
  { ..self, layout: self.layout.expand(shape.to_owned()), }
}

///|
/// Form base positions by suppressing the indexed axis. Values supply the
/// remaining displacement on that axis. No per-element offset table is needed.
fn Layout::index_grid(
  self : Layout,
  axis : Int32,
  ids : Indices,
) -> Layout raise TensorError {
  guard self.shape.length() == ids.layout.shape.length() else {
    raise ShapeError("indices and input must have equal rank")
  }
  for i, d in ids.layout.shape {
    guard i == axis || d <= self.shape[i] else {
      raise ShapeError("indices exceed input size at axis \{i}")
    }
  }
  let n = self.shape[axis]
  for id in ids.data {
    guard id >= 0 && id < n else {
      raise IndexError("index \{id} out of bounds for size \{n}")
    }
  }
  let strides = self.strides.copy()
  strides[axis] = 0
  Layout::view(ids.layout.shape, strides, self.offset)
}

///|
/// Accumulation is required for repeated coordinates, not just assignment.
/// Only fresh, dense destinations are passed here.
fn scatter_into(
  dest : Tensor,
  axis : Int32,
  ids : Indices,
  values : Tensor,
) -> Unit raise TensorError {
  let grid = dest.layout.index_grid(axis, ids)
  let pitch = dest.layout.strides[axis]
  for i in 0..<ids.numel() {
    let id = ids.data[ids.layout.position(i)]
    let pos = grid.position(i) + id * pitch
    dest.buf.write(
      pos,
      dest.buf.read(pos) + values.buf.read(values.layout.position(i)),
    )
  }
}

///|
fn gather_result(
  out : Tensor,
  input : Tensor,
  axis : Int32,
  ids : Indices,
) -> Tensor {
  let shape = input.layout.shape
  out.with_parent(input, g => {
    let grad = allocate_filled(shape, 0.0, dtype=g.dtype())
    scatter_into(grad, axis, ids, g)
    grad
  })
}

///|
/// Gather along one axis. The output shape equals the index shape. Indices
/// must be nonnegative, in range, and have the same rank as the input.
pub fn Tensor::gather(
  self : Tensor,
  axis : Int32,
  ids : Indices,
) -> Tensor raise TensorError {
  let a = axis_index(axis, self.rank())
  let grid = self.layout.index_grid(a, ids)
  let pitch = self.layout.strides[a]
  let out = allocate_filled(ids.layout.shape, 0.0, dtype=self.dtype())
  for i in 0..<ids.numel() {
    let id = ids.data[ids.layout.position(i)]
    out.buf.write(i, self.buf.read(grid.position(i) + id * pitch))
  }
  gather_result(out, self, a, ids)
}

///|
/// Return a new tensor with values added at integer coordinates. Multiple
/// occurrences of one coordinate contribute additively.
pub fn Tensor::scatter_add(
  self : Tensor,
  axis : Int32,
  ids : Indices,
  values : Tensor,
) -> Tensor raise TensorError {
  check_dtype(self, values)
  let a = axis_index(axis, self.rank())
  guard ids.layout.shape == values.layout.shape else {
    raise ShapeError("scatter indices and values must have the same shape")
  }
  let out = allocate_filled(self.layout.shape, 0.0, dtype=self.dtype())
  copy_into(self, out.buf, out.layout)
  scatter_into(out, a, ids, values)
  let edges : Array[Edge] = []
  if self.node is Some(parent) {
    edges.push({ parent, pullback: g => g, })
  }
  if values.node is Some(parent) {
    edges.push({ parent, pullback: g => g.gather(a, ids), })
  }
  out.with_edges(edges)
}

///|
/// Select the same list of indices for all slices on one axis. A dense
/// leading-axis selection copies contiguous blocks, e.g. embedding rows.
pub fn Tensor::index_select(
  self : Tensor,
  axis : Int32,
  items : ArrayView[Int32],
) -> Tensor raise TensorError {
  let a = axis_index(axis, self.rank())
  let shape = self.shape()
  shape[a] = items.length()
  ignore(checked_numel(shape))
  let strides = Array::make(self.rank(), 0)
  strides[a] = 1
  let ids : Indices = {
    data: FixedArray::from_array(items),
    layout: Layout::view(shape, strides, 0),
  }
  if a != 0 || !self.is_contiguous() {
    return self.gather(a, ids)
  }
  ignore(self.layout.index_grid(a, ids))
  let out = allocate_filled(shape, 0.0, dtype=self.dtype())
  let width = product(shape[1:])
  if width > 0 {
    for i, id in ids.data {
      let src = self.layout.offset + width * id
      match (self.buf, out.buf) {
        (Singles(x), Singles(y)) =>
          x.blit_to(y, len=width, src_offset=src, dst_offset=width * i)
        (Doubles(x), Doubles(y)) =>
          x.blit_to(y, len=width, src_offset=src, dst_offset=width * i)
        (Compact(_, x), Compact(_, y)) =>
          x.blit_to(y, len=width, src_offset=src, dst_offset=width * i)
        _ => raise DTypeError("index_select dtype mismatch")
      }
    }
  }
  gather_result(out, self, a, ids)
}

///|
/// Look up rows in a [vocabulary, channels] matrix. The result appends the
/// channel dimension to the index shape.
pub fn Tensor::embedding(
  self : Tensor,
  ids : Indices,
) -> Tensor raise TensorError {
  guard self.rank() == 2 else {
    raise ShapeError("embedding weights must be a matrix")
  }
  let shape = ids.shape()
  shape.push(self.layout.shape[1])
  ignore(checked_numel(shape))
  self.index_select(0, ids.to_array()).reshape(shape)
}
