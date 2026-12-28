///|
fn regularize(
  gradient : Tensor,
  weight : Tensor,
  decay : Double,
) -> Tensor raise TensorError {
  if decay == 0.0 {
    gradient
  } else {
    gradient.add(weight.scale(decay))
  }
}

///|
fn check_limit(max_norm : Double?) -> Unit raise TensorError {
  if max_norm is Some(limit) && !(limit >= 0.0 && limit.is_finite()) {
    raise @tensail.InvalidArgument("invalid maximum norm")
  }
}

///|
/// Apply one step. All parameters must have gradients from their current
/// leaf. Missing, stale or nonfinite gradients leave the whole group unchanged.
pub fn Optimizer::step(
  self : Optimizer,
  grads : Gradients,
  max_norm? : Double,
) -> StepStats raise TensorError {
  let raw = self.params.map(p => grads.get(p.value()))
  self.step_tensors(raw, max_norm?).unwrap()
}

///|
/// Use explicit VJPs from a compiled graph, in parameter order. Arrays
/// carry no leaf identities, so the caller owns the association. Pass
/// scaled=true only when the current loss_scale was the backward seed.
pub fn Optimizer::step_tensors(
  self : Optimizer,
  grads : ArrayView[Tensor],
  max_norm? : Double,
  scaled~ : Bool = false,
) -> StepStats? raise TensorError {
  guard self.count < @int.MAX_VALUE else {
    raise @tensail.InvalidArgument("step counter overflow")
  }
  let step = self.count + 1
  guard self.params.length() == grads.length() else {
    raise @tensail.GradientError("wrong number of gradients")
  }
  check_limit(max_norm)
  let scaling = if scaled {
    guard self.scaling is Some(state) else {
      raise @tensail.InvalidArgument(
        "enable loss scaling before supplying scaled gradients",
      )
    }
    Some(state)
  } else {
    None
  }
  let gradients = Array::makei(grads.length(), i => {
    let leaf = self.params[i].value()
    let dtype = compute_dtype(leaf.dtype())
    let raw = grads[i]
    guard raw.shape() == leaf.shape() else {
      raise @tensail.ShapeError("gradient \{i} has the wrong shape")
    }
    guard raw.dtype() == leaf.dtype() || raw.dtype() == dtype else {
      raise @tensail.DTypeError(
        "gradient \{i} must match the model or update precision",
      )
    }
    let g = raw.detach().cast(dtype)
    match scaling {
      None => g
      Some(s) => g.scale(1.0 / s.value)
    }
  })
  let mut norm = 0.0
  for g in gradients {
    norm = @math.hypot(norm, g.norm_value())
  }
  guard norm.is_finite() else {
    if scaling is Some(s) {
      self.scaling = Some(s.adjust(false))
      return None
    }
    raise @tensail.GradientError("nonfinite gradient norm")
  }
  let clip_scale = match max_norm {
    None => 1.0
    Some(limit) => (limit / (norm + 1.0e-6)).min(1.0)
  }
  let next : Array[Tensor] = []
  let rule = match self.rule {
    Sgd(momentum~, nesterov~, velocity~) => {
      let updated = []
      for i in 0..<self.params.length() {
        let w = self.weight(i)
        let raw = gradients[i]
        let clipped = if clip_scale < 1.0 { raw.scale(clip_scale) } else { raw }
        let g = regularize(clipped, w, self.decay)
        let direction = if momentum == 0.0 {
          g
        } else {
          let v = velocity[i].scale(momentum).add(g)
          updated.push(v)
          if nesterov {
            g.add(v.scale(momentum))
          } else {
            v
          }
        }
        next.push(w.sub(direction.scale(self.lr)))
      }
      Sgd(momentum~, nesterov~, velocity=updated)
    }
    Adam(beta1~, beta2~, eps~, decoupled~, first~, second~) => {
      let rate = self.lr / (1.0 - @math.pow(beta1, step.to_double()))
      let correction = 1.0 / (1.0 - @math.pow(beta2, step.to_double())).sqrt()
      let m = []
      let v = []
      let shrink = if decoupled { 1.0 - self.lr * self.decay } else { 1.0 }
      let l2 = if decoupled { 0.0 } else { self.decay }
      for i in 0..<self.params.length() {
        let (weight, mean, variance) = @tensail.adam_update(
          self.weight(i),
          gradients[i],
          first[i],
          second[i],
          beta1~,
          beta2~,
          eps~,
          rate~,
          correction~,
          clip=clip_scale,
          l2~,
          shrink~,
        )
        guard mean.all_finite() && variance.all_finite() else {
          raise @tensail.GradientError("nonfinite Adam moment")
        }
        m.push(mean)
        v.push(variance)
        next.push(weight)
      }
      Adam(beta1~, beta2~, eps~, decoupled~, first=m, second=v)
    }
  }
  self.publish(next)
  self.rule = rule
  self.count = step
  if scaling is Some(s) {
    self.scaling = Some(s.adjust(true))
  }
  Some({ step, grad_norm: norm, clip_scale, })
}
