///|
/// Subtract before exponentiation. Keep the shifted logits for log_softmax,
/// since adding a tiny log partition to a large anchor can lose every bit.
priv struct Partition {
  anchor : Tensor
  shifted : Tensor
  weights : Tensor
  total : Tensor
}

///|
fn partition(x : Tensor, axes : Array[Int32]) -> Partition raise TensorError {
  let logits = x.detach()
  let anchor = logits
    .max_axes(axes, keepdim=true)
    .map_raw(v => if v.is_inf() { 0.0 } else { v })
  let shifted = logits.sub(anchor)
  let weights = shifted.exp()
  let total = weights.sum_axes(axes, keepdim=true)
  { anchor, shifted, weights, total, }
}

///|
fn Tensor::normalize(
  self : Tensor,
  axis : Int32,
  log_space : Bool,
) -> Tensor raise TensorError {
  let a = axis_index(axis, self.rank().max(1))
  if self.numel() == 0 {
    return self
  }
  let axes = if self.rank() == 0 { [] } else { [a] }
  let p = partition(self, axes)
  if log_space {
    let result = p.shifted.sub(p.total.log())
    result.with_parent(self, g => {
      g.sub(result.exp().mul(g.sum_axes(axes, keepdim=true)))
    })
  } else {
    let result = p.weights.div(p.total)
    result.with_parent(self, g => {
      let correction = g.mul(result).sum_axes(axes, keepdim=true)
      g.sub(correction).mul(result)
    })
  }
}

///|
/// Normalize probabilities along an axis, by default the final axis.
pub fn Tensor::softmax(
  self : Tensor,
  axis~ : Int32 = -1,
) -> Tensor raise TensorError {
  self.normalize(axis, false)
}

///|
/// Stable log probabilities. Very small probabilities retain finite log values.
pub fn Tensor::log_softmax(
  self : Tensor,
  axis~ : Int32 = -1,
) -> Tensor raise TensorError {
  self.normalize(axis, true)
}

///|
/// Stable logarithm of the sum of exponentials. Empty reductions produce -∞.
pub fn Tensor::logsumexp(
  self : Tensor,
  axis? : Int32,
  keepdim~ : Bool = false,
) -> Tensor raise TensorError {
  let axes = selected_axes(self.rank(), axis)
  if axes.is_empty() {
    return self
  }
  let plan = reduction(self.layout, axes)
  let shape = if keepdim { plan.keep } else { plan.outer.shape }
  if plan.inner.len == 0 {
    let old = self.layout.shape
    let result = full(shape, @double.neg_infinity, dtype=self.dtype())
    return result.with_parent(self, g => zeros(old, dtype=g.dtype()))
  }
  let p = partition(self, axes)
  let result = p.total.log().add(p.anchor).reshape(shape)
  if !self.requires_grad() {
    return result
  }
  let probabilities = p.weights.div(p.total)
  let keep = plan.keep
  result.with_parent(self, g => g.reshape(keep).mul(probabilities))
}
