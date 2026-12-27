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
/// Accumulate a verified contiguous span with independent partial sums.
/// The ordinary sum, norm and centered sum of squares use this same traversal.
#inline
fn[T : Real] sum_span(
  input : MutArrayView[T],
  offset : Int32,
  count : Int32,
  squares : Bool,
  center : Double,
) -> Double {
  fn term(v : Double) -> Double {
    if squares {
      let d = v - center
      d * d
    } else {
      v
    }
  }
  let mut a = 0.0
  let mut b = 0.0
  let mut c = 0.0
  let mut d = 0.0
  let mut e = 0.0
  let mut f = 0.0
  let mut g = 0.0
  let mut h = 0.0
  let mut i = offset
  let end = offset + count
  while i <= end - 8 {
    a += term(input.unsafe_get(i).widen())
    b += term(input.unsafe_get(i + 1).widen())
    c += term(input.unsafe_get(i + 2).widen())
    d += term(input.unsafe_get(i + 3).widen())
    e += term(input.unsafe_get(i + 4).widen())
    f += term(input.unsafe_get(i + 5).widen())
    g += term(input.unsafe_get(i + 6).widen())
    h += term(input.unsafe_get(i + 7).widen())
    i += 8
  }
  let mut result = a + b + (c + d) + (e + f + (g + h))
  for j in i..<end {
    result += term(input.unsafe_get(j).widen())
  }
  result
}

///|
fn[T : Real] sum_kernel(
  x : FixedArray[T],
  plan : Reduction,
  mean : Bool,
) -> FixedArray[T] {
  let n = plan.inner.len
  let (block, step) = plan.inner.run()
  let input = x.mut_view()
  // Consecutive outputs may be columns of the same matrix. Accumulate
  // adjacent columns together, keeping the reduction order within each.
  let (width, stride) = plan.outer.run()
  let out = FixedArray::make(plan.outer.len, T::narrow(0.0))
  let divisor = if mean { n.to_double() } else { 1.0 }
  if stride == 1 && width >= 8 && block == n && step >= 8 {
    for base = 0; base < plan.outer.len; base = base + width {
      let start = plan.outer.position(base)
      let mut j = 0
      while j <= width - 8 {
        let mut a = 0.0
        let mut b = 0.0
        let mut c = 0.0
        let mut d = 0.0
        let mut e = 0.0
        let mut f = 0.0
        let mut g = 0.0
        let mut h = 0.0
        for p in 0..<n {
          let offset = start + j + p * step
          a += input.unsafe_get(offset).widen()
          b += input.unsafe_get(offset + 1).widen()
          c += input.unsafe_get(offset + 2).widen()
          d += input.unsafe_get(offset + 3).widen()
          e += input.unsafe_get(offset + 4).widen()
          f += input.unsafe_get(offset + 5).widen()
          g += input.unsafe_get(offset + 6).widen()
          h += input.unsafe_get(offset + 7).widen()
        }
        out[base + j] = T::narrow(a / divisor)
        out[base + j + 1] = T::narrow(b / divisor)
        out[base + j + 2] = T::narrow(c / divisor)
        out[base + j + 3] = T::narrow(d / divisor)
        out[base + j + 4] = T::narrow(e / divisor)
        out[base + j + 5] = T::narrow(f / divisor)
        out[base + j + 6] = T::narrow(g / divisor)
        out[base + j + 7] = T::narrow(h / divisor)
        j += 8
      }
      for col in j..<width {
        let mut s = 0.0
        for p in 0..<n {
          s += input.unsafe_get(start + col + p * step).widen()
        }
        out[base + col] = T::narrow(s / divisor)
      }
    }
    return out
  }
  for i in 0..<plan.outer.len {
    let start = plan.outer.position(i)
    let mut sum = 0.0
    for base = 0; base < n; base = base + block {
      let offset = start + plan.inner.position(base)
      if step == 1 && block >= 8 {
        sum += sum_span(input, offset, block, false, 0.0)
      } else {
        for p in 0..<block {
          sum += input.unsafe_get(offset + p * step).widen()
        }
      }
    }
    out[i] = T::narrow(sum / divisor)
  }
  out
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
  if recording.val is Some(r) {
    let x = r.require(self)
    let out = r.eager(() => self.reduce_sum(axes, keepdim, mean))
    let y = if axes.length() == self.rank() {
      x.reduce(None, keepdim, mean)
    } else if axes.length() == 1 {
      x.reduce(Some(axes[0]), keepdim, mean)
    } else {
      let mut reduced = x
      for axis in axes {
        reduced = reduced.reduce(Some(axis), true, mean)
      }
      reduced.reshape(out.layout.shape)
    }
    return recorded(out, y)
  }
  let plan = reduction(self.layout, axes)
  let shape = if keepdim { plan.keep } else { plan.outer.shape }
  let buf = match self.buf {
    Singles(x) => Singles(sum_kernel(x, plan, mean))
    Doubles(x) => Doubles(sum_kernel(x, plan, mean))
    Compact(kind, _) =>
      return self.cast(F32).reduce_sum(axes, keepdim, mean).cast(kind.dtype())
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
