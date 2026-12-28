///|
/// For compact model weights the optimizer owns a Float32 copy, keyed
/// by the exact published leaf. Replacing a parameter rebases its master
/// without silently reviving the previous value.
priv struct Master {
  leaf : Tensor
  weight : Tensor
}

///|
fn compute_dtype(dtype : @tensail.DType) -> @tensail.DType {
  match dtype {
    F16 | BF16 => F32
    F32 | F64 => dtype
  }
}

///|
fn Optimizer::weight(self : Optimizer, i : Int32) -> Tensor {
  let leaf = self.params[i].value()
  if self.masters.get(i) is Some(m) && physical_equal(leaf, m.leaf) {
    return m.weight
  }
  leaf.detach().cast(compute_dtype(leaf.dtype()))
}

///|
/// Check the narrowed weights before publishing any part of an update.
fn Optimizer::publish(
  self : Optimizer,
  next : Array[Tensor],
) -> Unit raise TensorError {
  let rounded = Array::makei(next.length(), i => {
    next[i].cast(self.params[i].value().dtype())
  })
  guard rounded.all(x => x.all_finite()) else {
    raise @tensail.GradientError("nonfinite parameter update")
  }
  for i, p in self.params {
    p.assign(rounded[i])
    if next[i].dtype() != rounded[i].dtype() {
      self.masters[i] = { leaf: p.value(), weight: next[i], }
    }
  }
}

///|
#derive(Eq)
priv struct Scaling {
  value : Double
  interval : Int32
  good : Int32
}

///|
/// Enable dynamic loss scaling or reset the scale after a change of regime.
/// Used by backward_step, explicitly scaled gradient arrays and new Metal sessions.
pub fn Optimizer::enable_loss_scaling(
  self : Optimizer,
  initial~ : Double = 65536.0,
  growth_interval~ : Int32 = 2000,
) -> Unit raise TensorError {
  let value = Float::from_double(initial).to_double()
  guard value > 0 && value.is_finite() && growth_interval > 0 else {
    raise @tensail.InvalidArgument(
      "expected a positive finite Float32 scale and growth interval",
    )
  }
  self.scaling = Some({ value, interval: growth_interval, good: 0, })
}

///|
/// Current scale for an explicit backward seed. None if scaling is disabled.
pub fn Optimizer::loss_scale(self : Optimizer) -> Double? {
  self.scaling.map(s => s.value)
}

///|
fn Scaling::adjust(self : Scaling, finite : Bool) -> Scaling {
  if finite && self.good + 1 < self.interval {
    return { ..self, good: self.good + 1, }
  }
  let factor = if finite { 2.0 } else { 0.5 }
  let x = Float::from_double(self.value * factor).to_double()
  // The scale may fall below one. Never let a representational limit
  // turn the next finite backward pass into a zero or infinite seed.
  let value = if x.is_finite() && x > 0 { x } else { self.value }
  { ..self, value, good: 0, }
}

///|
/// Differentiate one scalar. With loss scaling, unscale before measuring
/// the norm or applying weight decay. None denotes an overflow skip.
pub fn Optimizer::backward_step(
  self : Optimizer,
  loss : Tensor,
  max_norm? : Double,
) -> StepStats? raise TensorError {
  guard loss.numel() == 1 else {
    raise @tensail.GradientError("backward_step expects a scalar loss")
  }
  guard self.scaling is Some(s) else {
    return Some(self.step(loss.backward(), max_norm?))
  }
  let seed = @tensail.full(loss.shape(), s.value, dtype=loss.dtype())
  let grads = loss.backward(seed~)
  self.step_tensors(
    self.params.map(p => grads.get(p.value())),
    max_norm?,
    scaled=true,
  )
}
