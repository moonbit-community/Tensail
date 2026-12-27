///|
/// Prefer the first index on ties and propagate the first NaN.
fn Reduction::extreme(
  self : Reduction,
  data : Buffer,
  slice : Int32,
  largest : Bool,
) -> (Double, Int32) {
  let start = self.outer.position(slice)
  let mut value = data.read(start)
  let mut index = 0
  let (block, step) = self.inner.run()
  for base = 0; base < self.inner.len; base = base + block {
    let offset = start + self.inner.position(base)
    for i in 0..<block {
      let x = data.read(offset + i * step)
      if x.is_nan() {
        return (x, base + i)
      }
      if (largest && x > value) || (!largest && x < value) {
        value = x
        index = base + i
      }
    }
  }
  (value, index)
}

///|
fn Tensor::arg_extreme(
  self : Tensor,
  axis : Int32?,
  keepdim : Bool,
  largest : Bool,
) -> Indices raise TensorError {
  let plan = reduction(self.layout, selected_axes(self.rank(), axis))
  guard plan.inner.len > 0 else {
    raise ShapeError("no index for an empty reduction")
  }
  let shape = if keepdim { plan.keep } else { plan.outer.shape }
  let data = FixedArray::makei(plan.outer.len, i => {
    let (_, index) = plan.extreme(self.buf, i, largest)
    index
  })
  { data, layout: Layout::dense(shape), }
}

///|
/// First maximum index along an axis, or a flat logical index when omitted.
pub fn Tensor::argmax(
  self : Tensor,
  axis? : Int32,
  keepdim~ : Bool = false,
) -> Indices raise TensorError {
  self.arg_extreme(axis, keepdim, true)
}

///|
/// First minimum index along an axis, or a flat logical index when omitted.
pub fn Tensor::argmin(
  self : Tensor,
  axis? : Int32,
  keepdim~ : Bool = false,
) -> Indices raise TensorError {
  self.arg_extreme(axis, keepdim, false)
}

///|
fn Tensor::reduce_extreme(
  self : Tensor,
  axes : ArrayView[Int32],
  keepdim : Bool,
  largest : Bool,
) -> Tensor raise TensorError {
  if axes.is_empty() {
    return self
  }
  let plan = reduction(self.layout, axes)
  guard plan.inner.len > 0 else {
    raise ShapeError("no extremum for an empty reduction")
  }
  let shape = if keepdim { plan.keep } else { plan.outer.shape }
  let result = allocate_filled(shape, 0.0, dtype=self.dtype())
  for i in 0..<plan.outer.len {
    let (value, _) = plan.extreme(self.buf, i, largest)
    result.buf.write(i, value)
  }
  if !self.requires_grad() {
    return result
  }
  let x = self.detach()
  let keep = plan.keep
  let dims = axes.to_owned()
  result.with_parent(self, g => {
    let winners = x.eq(result.reshape(keep)).to_tensor(dtype=x.dtype())
    let counts = winners.sum_axes(dims, keepdim=true)
    winners.mul(g.reshape(keep).div(counts))
  })
}

///|
/// Maximum over an axis or the entire tensor. Ties split gradients equally.
pub fn Tensor::max(
  self : Tensor,
  axis? : Int32,
  keepdim~ : Bool = false,
) -> Tensor raise TensorError {
  self.reduce_extreme(selected_axes(self.rank(), axis), keepdim, true)
}

///|
/// Minimum over an axis or the entire tensor. Ties split gradients equally.
pub fn Tensor::min(
  self : Tensor,
  axis? : Int32,
  keepdim~ : Bool = false,
) -> Tensor raise TensorError {
  self.reduce_extreme(selected_axes(self.rank(), axis), keepdim, false)
}

///|
/// Reduce multiple axes by maximum.
pub fn Tensor::max_axes(
  self : Tensor,
  axes : ArrayView[Int32],
  keepdim~ : Bool = false,
) -> Tensor raise TensorError {
  self.reduce_extreme(axes, keepdim, true)
}

///|
/// Reduce multiple axes by minimum.
pub fn Tensor::min_axes(
  self : Tensor,
  axes : ArrayView[Int32],
  keepdim~ : Bool = false,
) -> Tensor raise TensorError {
  self.reduce_extreme(axes, keepdim, false)
}

///|
fn Tensor::pair_extreme(
  self : Tensor,
  other : Tensor,
  largest : Bool,
) -> Tensor raise TensorError {
  check_dtype(self, other)
  let shape = broadcast_shape(self.layout.shape, other.layout.shape)
  let a = self.layout.expand(shape)
  let b = other.layout.expand(shape)
  let result = allocate_filled(shape, 0.0, dtype=self.dtype())
  for i in 0..<result.numel() {
    let x = self.buf.read(a.position(i))
    let y = other.buf.read(b.position(i))
    let choose_x = x.is_nan() || (if largest { x >= y } else { x <= y })
    result.buf.write(i, if choose_x { x } else { y })
  }
  if !self.requires_grad() && !other.requires_grad() {
    return result
  }
  let lhs = self.detach()
  let rhs = other.detach()
  let edges : Array[Edge] = []
  if self.node is Some(parent) {
    edges.push({ parent, pullback: g => extreme_grad(lhs, rhs, g, largest), })
  }
  if other.node is Some(parent) {
    edges.push({ parent, pullback: g => extreme_grad(rhs, lhs, g, largest), })
  }
  result.with_edges(edges)
}

///|
fn extreme_grad(
  x : Tensor,
  y : Tensor,
  g : Tensor,
  largest : Bool,
) -> Tensor raise TensorError {
  let a = x.layout.expand(g.layout.shape)
  let b = y.layout.expand(g.layout.shape)
  let result = allocate_filled(g.layout.shape, 0.0, dtype=g.dtype())
  for i in 0..<g.numel() {
    let u = x.buf.read(a.position(i))
    let v = y.buf.read(b.position(i))
    let grad = g.buf.read(g.layout.position(i))
    if u == v {
      result.buf.write(i, grad * 0.5)
    } else if u.is_nan() || v.is_nan() || (if largest { u > v } else { u < v }) {
      result.buf.write(i, grad)
    }
  }
  result.sum_to(x.layout.shape)
}

///|
/// Elementwise maximum with broadcasting and equal gradient sharing on ties.
pub fn Tensor::maximum(
  self : Tensor,
  other : Tensor,
) -> Tensor raise TensorError {
  self.pair_extreme(other, true)
}

///|
/// Elementwise minimum with broadcasting and equal gradient sharing on ties.
pub fn Tensor::minimum(
  self : Tensor,
  other : Tensor,
) -> Tensor raise TensorError {
  self.pair_extreme(other, false)
}
