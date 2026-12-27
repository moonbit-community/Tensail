///|
/// An output position supplies the base address. The reduced axes supply a
/// relative offset. Neither transposes nor broadcast inputs need packing.
priv struct Reduction {
  outer : Layout
  inner : Layout
  keep : Array[Int32]
}

///|
fn reduction(
  layout : Layout,
  axes : ArrayView[Int32],
) -> Reduction raise TensorError {
  let rank = layout.shape.length()
  let mask = Array::make(rank, false)
  for axis in axes {
    let i = axis_index(axis, rank)
    guard !mask[i] else {
      raise ShapeError("reduction axis \{i} appears twice")
    }
    mask[i] = true
  }
  let outer = []
  let outer_steps = []
  let inner = []
  let inner_steps = []
  let keep = layout.shape.copy()
  for i, d in layout.shape {
    if mask[i] {
      inner.push(d)
      inner_steps.push(layout.strides[i])
      keep[i] = 1
    } else {
      outer.push(d)
      outer_steps.push(layout.strides[i])
    }
  }
  {
    outer: Layout::view(outer, outer_steps, layout.offset),
    inner: Layout::view(inner, inner_steps, 0),
    keep,
  }
}

///|
fn selected_axes(rank : Int32, axis : Int32?) -> Array[Int32] {
  match axis {
    Some(i) => [i]
    None => Array::makei(rank, i => i)
  }
}

///|
fn[T : Real] sum_kernel(
  x : FixedArray[T],
  plan : Reduction,
  mean : Bool,
) -> FixedArray[T] {
  let n = plan.inner.len
  let (block, step) = plan.inner.run()
  FixedArray::makei(plan.outer.len, i => {
    let start = plan.outer.position(i)
    let mut sum = 0.0
    for base = 0; base < n; base = base + block {
      let offset = start + plan.inner.position(base)
      for j in 0..<block {
        sum += x[offset + j * step].widen()
      }
    }
    T::narrow(if mean { sum / n.to_double() } else { sum })
  })
}

///|
fn Tensor::reduce_sum(
  self : Tensor,
  axes : ArrayView[Int32],
  keepdim : Bool,
  mean : Bool,
) -> Tensor raise TensorError {
  if axes.is_empty() {
    return self
  }
  let plan = reduction(self.layout, axes)
  let shape = if keepdim { plan.keep } else { plan.outer.shape }
  let buf = match self.buf {
    Singles(x) => Singles(sum_kernel(x, plan, mean))
    Doubles(x) => Doubles(sum_kernel(x, plan, mean))
  }
  let old = self.layout.shape
  let keep = plan.keep
  let count = plan.inner.len
  dense(buf, shape).with_parent(self, g => {
    let grad = if mean && count != 0 {
      g.scale(1.0 / count.to_double())
    } else {
      g
    }
    grad.reshape(keep).broadcast_to(old)
  })
}

///|
/// Sum over one axis or all axes. The identity of an empty sum is zero.
pub fn Tensor::sum(
  self : Tensor,
  axis? : Int32,
  keepdim~ : Bool = false,
) -> Tensor raise TensorError {
  self.reduce_sum(selected_axes(self.rank(), axis), keepdim, false)
}

///|
/// Sum over distinct axes. An empty list is the identity.
pub fn Tensor::sum_axes(
  self : Tensor,
  axes : ArrayView[Int32],
  keepdim~ : Bool = false,
) -> Tensor raise TensorError {
  self.reduce_sum(axes, keepdim, false)
}

///|
/// Arithmetic mean over one axis or all axes. Empty means are NaN.
pub fn Tensor::mean(
  self : Tensor,
  axis? : Int32,
  keepdim~ : Bool = false,
) -> Tensor raise TensorError {
  self.reduce_sum(selected_axes(self.rank(), axis), keepdim, true)
}

///|
/// Arithmetic mean over distinct axes.
pub fn Tensor::mean_axes(
  self : Tensor,
  axes : ArrayView[Int32],
  keepdim~ : Bool = false,
) -> Tensor raise TensorError {
  self.reduce_sum(axes, keepdim, true)
}

///|
/// Undo a forward broadcast, including rank promotion and zero extents.
fn Tensor::sum_to(
  self : Tensor,
  shape : Array[Int32],
) -> Tensor raise TensorError {
  if self.layout.shape == shape {
    return self
  }
  let lead = self.rank() - shape.length()
  let axes = []
  for i, n in self.layout.shape {
    if i < lead || (n != 1 && shape[i - lead] == 1) {
      axes.push(i)
    }
  }
  self.sum_axes(axes).reshape(shape)
}
