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
  if clip_scale < 1.0 {
    for i, g in gradients {
      gradients[i] = g.scale(clip_scale)
    }
  }
  let next : Array[Tensor] = []
  let rule = match self.rule {
    Sgd(momentum~, nesterov~, velocity~) => {
      let updated = []
      for i, p in self.params {
        let w = p.value(mode=Eval)
        let g = regularize(gradients[i], w, self.decay)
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
      for i, p in self.params {
        let w = p.value(mode=Eval)
        let g = if decoupled {
          gradients[i]
        } else {
          regularize(gradients[i], w, self.decay)
        }
        let mean = first[i].scale(beta1).add(g.scale(1.0 - beta1))
        let variance = second[i].scale(beta2).add(g.square().scale(1.0 - beta2))
        guard mean.all_finite() && variance.all_finite() else {
          raise @tensail.GradientError("nonfinite Adam moment")
        }
        m.push(mean)
        v.push(variance)
        let denom = variance.sqrt().scale(correction).shift(eps)
        let base = if decoupled && self.decay != 0.0 {
          w.scale(1.0 - self.lr * self.decay)
        } else {
          w
        }
        next.push(base.sub(mean.div(denom).scale(rate)))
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
