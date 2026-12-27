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
fn finite_anchor(v : Double) -> Double {
  if v.is_inf() {
    0.0
  } else {
    v
  }
}

///|
fn partition(x : Tensor, axes : Array[Int32]) -> Partition raise TensorError {
  let logits = x.detach()
  let anchor = logits.max_axes(axes, keepdim=true).map_raw(finite_anchor)
  let shifted = logits.sub(anchor)
  let weights = shifted.exp()
  let total = weights.sum_axes(axes, keepdim=true)
  { anchor, shifted, weights, total, }
}

///|
priv enum Normalization {
  Probabilities
  LogProbabilities
  Masked
}

///|
fn Tensor::normalize(
  self : Tensor,
  axis : Int32,
  kind : Normalization,
) -> Tensor raise TensorError {
  let a = axis_index(axis, self.rank().max(1))
  if self.numel() == 0 {
    return self
  }
  if recording.val is Some(r) {
    guard !(kind is Masked) else {
      raise CaptureError("capture requires an unmasked softmax")
    }
    let swap = a != self.rank().max(1) - 1
    let input = r.require(self)
    let x = if swap { input.transpose(a, -1) } else { input }
    let y = if kind is LogProbabilities { x.log_softmax() } else { x.softmax() }
    let expr = if swap { y.transpose(a, -1) } else { y }
    return recorded(r.eager(() => self.normalize(axis, kind)), expr)
  }
  if self.buf is Compact(fmt, _) {
    return self.cast(F32).normalize(a, kind).cast(fmt.dtype())
  }
  let axes = if self.rank() == 0 { [] } else { [a] }
  let result = if self.is_contiguous() && a == self.rank() - 1 {
    self.softmax_rows(self.layout.shape[a], kind)
  } else {
    let p = partition(self, axes)
    match kind {
      LogProbabilities => p.shifted.sub(p.total.log())
      Probabilities => p.weights.div(p.total)
      // The probabilities and pullback of a fully masked slice are zero.
      Masked =>
        p.weights.div(p.total.map_raw(v => if v == 0.0 { 1.0 } else { v }))
    }
  }
  if kind is LogProbabilities {
    result.with_parent(self, g => {
      g.sub(result.exp().mul(g.sum_axes(axes, keepdim=true)))
    })
  } else {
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
  self.normalize(axis, Probabilities)
}

///|
/// Stable log probabilities. Very small probabilities retain finite log values.
pub fn Tensor::log_softmax(
  self : Tensor,
  axis~ : Int32 = -1,
) -> Tensor raise TensorError {
  self.normalize(axis, LogProbabilities)
}

///|
/// Stable logarithm of the sum of exponentials. Empty reductions produce -∞.
pub fn Tensor::logsumexp(
  self : Tensor,
  axis? : Int32,
  keepdim~ : Bool = false,
) -> Tensor raise TensorError {
  if self.buf is Compact(fmt, _) {
    return self.cast(F32).logsumexp(axis?, keepdim~).cast(fmt.dtype())
  }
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

///|
/// True entries participate. Mask dimensions must broadcast to the logits.
/// A slice with no permitted entries has zero probabilities and gradients.
pub fn Tensor::masked_softmax(
  self : Tensor,
  mask : Mask,
  axis~ : Int32 = -1,
) -> Tensor raise TensorError {
  let allowed = mask.broadcast_to(self.layout.shape)
  self
  .masked_fill(allowed.invert(), @double.neg_infinity)
  .normalize(axis, Masked)
}
