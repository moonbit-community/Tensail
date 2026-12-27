///|
/// Copy between layouts of the same shape. The destination is private and
/// unpublished, with no overlap among its elements.
fn copy_into(from : Tensor, to : Buffer, layout : Layout) -> Unit {
  if from.numel() == 0 {
    return
  }
  let (a, sa) = from.layout.run()
  let (b, sb) = layout.run()
  let block = a.min(b)
  for base = 0; base < from.numel(); base = base + block {
    let src = from.layout.position(base)
    let dst = layout.position(base)
    match (from.buf, to) {
      (Singles(x), Singles(y)) => copy_run(x, y, src, dst, sa, sb, block)
      (Doubles(x), Doubles(y)) => copy_run(x, y, src, dst, sa, sb, block)
      (Singles(x), Doubles(y)) => convert_run(x, y, src, dst, sa, sb, block)
      (Doubles(x), Singles(y)) => convert_run(x, y, src, dst, sa, sb, block)
      (Singles(x), Compact(kind, y)) if sa == 1 && sb == 1 =>
        kind.pack_run(x, y, src, dst, block)
      (Compact(kind, x), Singles(y)) if sa == 1 && sb == 1 =>
        kind.unpack_run(x, y, src, dst, block)
      (Compact(a, x), Compact(b, y)) if a == b =>
        copy_run(x, y, src, dst, sa, sb, block)
      _ =>
        for j in 0..<block {
          to.write(dst + j * sb, from.buf.read(src + j * sa))
        }
    }
  }
}

///|
fn[T] copy_run(
  x : FixedArray[T],
  y : FixedArray[T],
  src : Int32,
  dst : Int32,
  sa : Int32,
  sb : Int32,
  n : Int32,
) -> Unit {
  if sa == 1 && sb == 1 {
    x.blit_to(y, len=n, src_offset=src, dst_offset=dst)
  } else {
    let from = x.mut_view()
    let to = y.mut_view()
    for i in 0..<n {
      to.unsafe_set(dst + i * sb, from.unsafe_get(src + i * sa))
    }
  }
}

///|
fn[A : Real, B : Real] convert_run(
  x : FixedArray[A],
  y : FixedArray[B],
  src : Int32,
  dst : Int32,
  sa : Int32,
  sb : Int32,
  n : Int32,
) -> Unit {
  for i in 0..<n {
    y[dst + i * sb] = B::narrow(x[src + i * sa].widen())
  }
}

///|
/// Return the same tensor when already row-major, otherwise pack logical values.
pub fn Tensor::contiguous(self : Tensor) -> Tensor {
  let value = self.make_contiguous()
  value.observed(self, x => x.graph.record(Contiguous, [x.id], x.dims()))
}

///|
fn Tensor::make_contiguous(self : Tensor) -> Tensor {
  if self.layout.contiguous {
    return self
  }
  let result = dense(
    Buffer::filled(self.numel(), 0.0, self.buf.dtype()),
    self.layout.shape,
  )
  copy_into(self, result.buf, result.layout)
  { ..result, node: self.node, }
}

///|
/// Convert storage precision. Backward converts gradients to the input precision.
pub fn Tensor::cast(self : Tensor, dtype : DType) -> Tensor {
  capture_barrier("apply mixed precision to the plan after capture")
  let old = self.buf.dtype()
  if old == dtype {
    return self
  }
  let result = dense(
    Buffer::filled(self.numel(), 0.0, dtype),
    self.layout.shape,
  )
  copy_into(self, result.buf, result.layout)
  result.with_parent(self, g => g.cast(old))
}

///|
fn Tensor::as_view(self : Tensor, layout : Layout) -> Tensor {
  { buf: self.buf, layout, node: None, trace: None, }
}

///|
fn Tensor::do_reshape(
  self : Tensor,
  shape : Array[Int32],
  copy~ : Bool,
) -> Tensor raise TensorError {
  let old = self.layout.shape
  if shape == old {
    return self
  }
  let result = match self.layout.reshape_view(shape) {
    Some(layout) => self.as_view(layout)
    None if copy => self.make_contiguous().as_view(Layout::dense(shape))
    None => raise ShapeError("view crosses a stride discontinuity, use reshape")
  }
  let out = result.with_parent(self, g => g.reshape(old))
  if recording.val is Some(r) {
    let x = r.require(self)
    return recorded(out, r.graph.record(Reshape(copy~), [x.id], shape))
  }
  out
}

///|
/// Reshape without copying. One dimension may be inferred with -1.
pub fn Tensor::view(
  self : Tensor,
  shape : ArrayView[Int32],
) -> Tensor raise TensorError {
  self.do_reshape(inferred_shape(shape, self.numel()), copy=false)
}

///|
/// Reshape in logical row-major order, copying only when required.
pub fn Tensor::reshape(
  self : Tensor,
  shape : ArrayView[Int32],
) -> Tensor raise TensorError {
  self.do_reshape(inferred_shape(shape, self.numel()), copy=true)
}

///|
/// Combine the inclusive range of axes into one dimension.
pub fn Tensor::flatten(
  self : Tensor,
  start~ : Int32 = 0,
  end~ : Int32 = -1,
) -> Tensor raise TensorError {
  if self.rank() == 0 {
    ignore(axis_index(start, 1))
    ignore(axis_index(end, 1))
    return self.reshape([1])
  }
  let first = axis_index(start, self.rank())
  let last = axis_index(end, self.rank())
  guard first <= last else { raise ShapeError("flatten axes are reversed") }
  let s = self.layout.shape
  let shape = s[:first].to_owned()
  shape.push(product(s[first:last + 1]))
  shape.append(s[last + 1:])
  self.reshape(shape)
}

///|
/// Add a singleton dimension as a view.
pub fn Tensor::unsqueeze(
  self : Tensor,
  axis : Int32,
) -> Tensor raise TensorError {
  let shape = self.shape()
  shape.insert(axis_index(axis, self.rank() + 1), 1)
  self.do_reshape(shape, copy=false)
}

///|
/// Remove all singleton dimensions or the specified singleton dimension.
pub fn Tensor::squeeze(
  self : Tensor,
  axis? : Int32,
) -> Tensor raise TensorError {
  let shape = match axis {
    Some(a) => {
      let i = axis_index(a, self.rank())
      guard self.layout.shape[i] == 1 else {
        raise ShapeError("squeeze requires a singleton")
      }
      let result = self.shape()
      ignore(result.remove(i))
      result
    }
    None => self.layout.shape.filter(d => d != 1)
  }
  self.do_reshape(shape, copy=false)
}

///|
/// Reorder axes without copying storage. Negative axes are allowed.
pub fn Tensor::permute(
  self : Tensor,
  axes : ArrayView[Int32],
) -> Tensor raise TensorError {
  let order = permutation(self.rank(), axes)
  let shape = order.map(i => self.layout.shape[i])
  let strides = order.map(i => self.layout.strides[i])
  let result = self.as_view(Layout::view(shape, strides, self.layout.offset))
  result
  .with_parent(self, g => g.permute(inverse_order(order)))
  .observed(self, x => x.reorder(order))
}

///|
/// Swap any two axes without copying.
pub fn Tensor::transpose(
  self : Tensor,
  a : Int32,
  b : Int32,
) -> Tensor raise TensorError {
  let i = axis_index(a, self.rank())
  let j = axis_index(b, self.rank())
  if i == j {
    return self
  }
  let shape = self.shape()
  let strides = self.layout.strides.copy()
  shape.swap(i, j)
  strides.swap(i, j)
  let result = self.as_view(Layout::view(shape, strides, self.layout.offset))
  let out = result.with_parent(self, g => g.transpose(i, j))
  if recording.val is Some(r) {
    return recorded(out, r.require(self).transpose(i, j))
  }
  out
}

///|
/// Transpose the final two dimensions.
pub fn Tensor::t(self : Tensor) -> Tensor raise TensorError {
  self.transpose(-2, -1)
}

///|
/// Reverse an axis by changing the offset and negating its stride.
pub fn Tensor::flip(self : Tensor, axis : Int32) -> Tensor raise TensorError {
  let i = axis_index(axis, self.rank())
  if self.numel() == 0 || self.layout.shape[i] == 1 {
    return self
  }
  let strides = self.layout.strides.copy()
  let offset = self.layout.offset + (self.layout.shape[i] - 1) * strides[i]
  strides[i] = -strides[i]
  let result = self.as_view(Layout::view(self.layout.shape, strides, offset))
  result.with_parent(self, g => g.flip(i))
}

///|
fn Layout::slice(
  self : Layout,
  axis : Int32,
  start : Int32,
  count : Int32,
  step : Int32,
) -> Layout {
  let shape = self.shape.copy()
  let strides = self.strides.copy()
  shape[axis] = count
  let offset = if count == 0 || self.len == 0 {
    self.offset
  } else {
    self.offset + start * strides[axis]
  }
  if count > 1 {
    strides[axis] *= step
  }
  Layout::view(shape, strides, offset)
}

///|
/// Half-open interval [start, end) with positive step. Bounds may count from
/// the end. Use flip for negative strides.
pub fn Tensor::slice(
  self : Tensor,
  axis : Int32,
  start : Int32,
  end : Int32,
  step~ : Int32 = 1,
) -> Tensor raise TensorError {
  self.slice_view(slice_bounds(self.layout.shape, axis, start, end, step))
}

///|
fn Tensor::slice_view(self : Tensor, slice : AxisSlice) -> Tensor {
  let old = self.layout.shape
  let result = self.as_view(slice.layout(self.layout))
  result
  .with_parent(self, g => slice.scatter(g, old))
  .observed(self, x => x.slice_view(slice))
}

///|
/// Keep a consecutive range of elements along one axis.
pub fn Tensor::narrow(
  self : Tensor,
  axis : Int32,
  start : Int32,
  length : Int32,
) -> Tensor raise TensorError {
  let n = self.size(axis)
  guard start >= 0 && length >= 0 && start <= n - length else {
    raise IndexError("narrow exceeds the axis bounds")
  }
  self.slice(axis, start, start + length)
}

///|
/// Choose one index and remove its axis.
pub fn Tensor::select(
  self : Tensor,
  axis : Int32,
  index : Int32,
) -> Tensor raise TensorError {
  self.narrow(axis, index_at(index, self.size(axis)), 1).squeeze(axis~)
}

///|
/// Expand singleton or missing leading dimensions using zero strides.
pub fn Tensor::broadcast_to(
  self : Tensor,
  shape : ArrayView[Int32],
) -> Tensor raise TensorError {
  ignore(checked_numel(shape))
  let old = self.layout.shape
  let layout = self.layout.expand(shape.to_owned())
  let out = self.as_view(layout).with_parent(self, g => g.sum_to(old))
  if recording.val is Some(r) {
    return recorded(out, r.require(self).broadcast_to(shape))
  }
  out
}

///|
fn permutation(
  rank : Int32,
  axes : ArrayView[Int32],
) -> Array[Int32] raise TensorError {
  guard axes.length() == rank else {
    raise ShapeError("permutation must include every axis")
  }
  let seen = Array::make(rank, false)
  Array::makei(rank, i => {
    let axis = axis_index(axes[i], rank)
    guard !seen[axis] else { raise ShapeError("axis \{axis} appears twice") }
    seen[axis] = true
    axis
  })
}

///|
fn inverse_order(order : Array[Int32]) -> Array[Int32] {
  let inverse = Array::make(order.length(), 0)
  for i, j in order {
    inverse[j] = i
  }
  inverse
}

///|
priv struct AxisSlice {
  axis : Int32
  start : Int32
  count : Int32
  step : Int32
}

///|
fn slice_bounds(
  shape : Array[Int32],
  axis : Int32,
  start : Int32,
  end : Int32,
  step : Int32,
) -> AxisSlice raise TensorError {
  let i = axis_index(axis, shape.length())
  let n = shape[i]
  let lo = if start < 0 { start + n } else { start }
  let hi = if end < 0 { end + n } else { end }
  guard step > 0 && lo >= 0 && lo <= hi && hi <= n else {
    raise IndexError(
      "invalid slice [\{start}, \{end}) with step \{step} for size \{n}",
    )
  }
  let count = if lo == hi { 0 } else { 1 + (hi - lo - 1) / step }
  { axis: i, start: lo, count, step, }
}

///|
fn AxisSlice::layout(self : AxisSlice, input : Layout) -> Layout {
  input.slice(self.axis, self.start, self.count, self.step)
}

///|
fn AxisSlice::scatter(
  self : AxisSlice,
  g : Tensor,
  shape : Array[Int32],
) -> Tensor raise TensorError {
  let out = allocate_filled(shape, 0.0, dtype=g.dtype())
  copy_into(g, out.buf, self.layout(out.layout))
  out
}
