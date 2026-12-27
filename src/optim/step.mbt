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
/// Apply one step. All parameters must have gradients from their current
/// leaf. Missing, stale or nonfinite gradients leave the whole group unchanged.
pub fn Optimizer::step(
  self : Optimizer,
  grads : Gradients,
  max_norm? : Double,
) -> StepStats raise TensorError {
  guard self.count < @int.MAX_VALUE else {
    raise @tensail.InvalidArgument("step counter overflow")
  }
  let step = self.count + 1
  let gradients = self.params.map(p => grads.get(p.value()))
  let mut norm = 0.0
  for g in gradients {
    norm = @math.hypot(norm, g.norm_value())
  }
  guard norm.is_finite() else {
    raise @tensail.GradientError("nonfinite gradient norm")
  }
  let clip_scale = match max_norm {
    None => 1.0
    Some(limit) => {
      guard limit >= 0.0 && limit.is_finite() else {
        raise @tensail.InvalidArgument("invalid maximum norm")
      }
      (limit / (norm + 1.0e-6)).min(1.0)
    }
  }
  let next : Array[Tensor] = []
  let rule = match self.rule {
    Sgd(momentum~, nesterov~, velocity~) => {
      let updated = []
      for i, p in self.params {
        let w = p.value(mode=Eval)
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
      for i, p in self.params {
        let (weight, mean, variance) = @tensail.adam_update(
          p.value(mode=Eval),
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
  guard next.all(x => x.all_finite()) else {
    raise @tensail.GradientError("nonfinite parameter update")
  }
  // Candidate shapes and dtypes follow directly from this group's parameters.
  for i, p in self.params {
    p.assign(next[i])
  }
  self.rule = rule
  self.count = step
  { step, grad_norm: norm, clip_scale, }
}
