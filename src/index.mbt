///|
/// Integer coordinates have their own storage and never carry gradients.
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
  let result : Indices = match self.layout.reshape_view(dims) {
    Some(layout) => { ..self, layout, }
    None =>
      {
        data: FixedArray::makei(self.numel(), i => {
          self.data[self.layout.position(i)]
        }),
        layout: Layout::dense(dims),
      }
  }
  if recording.val is Some(r) && r.index(self) is Some(ids) {
    r.indices.push((result, ids.reshape(dims)))
  }
  result
}

///|
/// Broadcast a grid of indices without materializing repetitions.
pub fn Indices::broadcast_to(
  self : Indices,
  shape : ArrayView[Int32],
) -> Indices raise TensorError {
  ignore(checked_numel(shape))
  let layout = self.layout.expand(shape.to_owned())
  // Expansion from a singleton to a zero extent has no logical indices.
  let result = if layout.len == 0 {
    indices([], layout.shape)
  } else {
    { ..self, layout, }
  }
  if recording.val is Some(r) && r.index(self) is Some(ids) {
    r.indices.push((result, ids.broadcast_to(shape)))
  }
  result
}

///|
fn check_grid(
  source : Array[Int32],
  axis : Int32,
  shape : Array[Int32],
) -> Unit raise TensorError {
  guard source.length() == shape.length() else {
    raise ShapeError("indices and input must have equal rank")
  }
  for i, d in shape {
    guard i == axis || d <= source[i] else {
      raise ShapeError("indices exceed input size at axis \{i}")
    }
  }
}

///|
/// Form base positions by suppressing the indexed axis. Values supply the
/// remaining displacement on that axis. No per-element offset table is needed.
fn Layout::index_grid(
  self : Layout,
  axis : Int32,
  ids : Indices,
) -> Layout raise TensorError {
  check_grid(self.shape, axis, ids.layout.shape)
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
  if recording.val is Some(r) {
    let expr = r.require(self).gather(axis, r.require_indices(ids))
    return r.placeholder(expr)
  }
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
  if recording.val is Some(r) {
    let expr = r
      .require(self)
      .scatter_add(axis, r.require_indices(ids), r.require(values))
    return r.placeholder(expr)
  }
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
  capture_forbidden("use take with an index input during capture")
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
/// Select the same slices at every other coordinate. The index shape
/// replaces the selected axis, including when it is a scalar.
pub fn Tensor::take(
  self : Tensor,
  axis : Int32,
  ids : Indices,
) -> Tensor raise TensorError {
  if recording.val is Some(r) {
    let expr = r.require(self).take(axis, r.require_indices(ids))
    return r.placeholder(expr)
  }
  let axis = axis_index(axis, self.rank())
  let shape = take_shape(self.layout.shape, axis, ids.layout.shape)
  self.index_select(axis, ids.to_array()).reshape(shape)
}

///|
/// Look up rows in a [vocabulary, channels] matrix. The result appends the
/// channel dimension to the index shape. A padding row is still read but
/// receives no gradient. Frequency scaling averages repeated contributions.
pub fn Tensor::embedding(
  self : Tensor,
  ids : Indices,
  padding_idx? : Int32,
  scale_grad_by_freq~ : Bool = false,
) -> Tensor raise TensorError {
  guard self.rank() == 2 else {
    raise ShapeError("embedding weights must be a matrix")
  }
  if recording.val is Some(r) {
    let expr = r
      .require(self)
      .embedding(r.require_indices(ids), padding_idx?, scale_grad_by_freq~)
    return r.placeholder(expr)
  }
  if padding_idx is None && !scale_grad_by_freq {
    return self.take(0, ids)
  }
  let shape = self.layout.shape
  let pad = padding_idx.map(i => index_at(i, shape[0]))
  self
  .detach()
  .take(0, ids)
  .with_parent(self, g => {
    let sum = embedding_sum(shape, ids, g, pad)
    if !scale_grad_by_freq {
      return sum
    }
    let ones = allocate_filled(ids.layout.shape + [1], 1, dtype=g.dtype())
    let counts = embedding_sum([shape[0], 1], ids, ones, None)
    sum.div(counts.clamp(1, @int.MAX_VALUE.to_double()))
  })
}

///|
fn embedding_sum(
  shape : Array[Int32],
  ids : Indices,
  g : Tensor,
  pad : Int32?,
) -> Tensor raise TensorError {
  let grad = allocate_filled(shape, 0, dtype=g.dtype())
  let grid = ids.reshape([ids.numel(), 1]).broadcast_to([ids.numel(), shape[1]])
  scatter_into(grad, 0, grid, g.reshape(grid.layout.shape))
  if pad is Some(row) {
    for j in 0..<shape[1] {
      grad.buf.write(row * shape[1] + j, 0)
    }
  }
  grad
}
