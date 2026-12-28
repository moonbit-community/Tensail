///|
/// Mean and Sum reduce all per-example (or per-element) losses.
#derive(Debug, Eq)
pub(all) enum Reduction {
  Mean
  Sum
  Unreduced
}

///|
fn reduce_loss(
  loss : Tensor,
  reduction : Reduction,
) -> Tensor raise TensorError {
  match reduction {
    Mean => loss.mean()
    Sum => loss.sum()
    Unreduced => loss
  }
}

///|
fn check_target(prediction : Tensor, target : Tensor) -> Unit raise TensorError {
  guard prediction.shape() == target.shape() else {
    raise @tensail.ShapeError("loss target must match the prediction shape")
  }
}

///|
/// Mean squared error. Shapes must match exactly to avoid accidental outer products.
pub fn mse_loss(
  prediction : Tensor,
  target : Tensor,
  reduction~ : Reduction = Mean,
) -> Tensor raise TensorError {
  check_target(prediction, target)
  reduce_loss(prediction.sub(target).square(), reduction)
}

///|
/// Absolute error.
pub fn l1_loss(
  prediction : Tensor,
  target : Tensor,
  reduction~ : Reduction = Mean,
) -> Tensor raise TensorError {
  check_target(prediction, target)
  reduce_loss(prediction.sub(target).abs(), reduction)
}

///|
/// Quadratic near zero, linear beyond delta.
pub fn huber_loss(
  prediction : Tensor,
  target : Tensor,
  delta~ : Double = 1.0,
  reduction~ : Reduction = Mean,
) -> Tensor raise TensorError {
  check_target(prediction, target)
  guard delta > 0.0 && delta.is_finite() else {
    raise @tensail.InvalidArgument("Huber delta must be positive and finite")
  }
  let diff = prediction.sub(target)
  let small = diff.clamp(-delta, delta)
  let large = diff.sub(small)
  reduce_loss(
    small.square().scale(0.5).add(large.abs().scale(delta)),
    reduction,
  )
}

///|
/// Negative log likelihood for integer targets and class-last log probabilities.
pub fn nll_loss(
  log_probs : Tensor,
  targets : @tensail.Indices,
  reduction~ : Reduction = Mean,
) -> Tensor raise TensorError {
  let shape = log_probs.shape()
  guard shape.pop() is Some(classes) && classes > 0 else {
    raise @tensail.ShapeError("loss needs a nonempty class dimension")
  }
  guard targets.shape() == shape else {
    raise @tensail.ShapeError(
      "target shape must match the non-class dimensions",
    )
  }
  shape.push(1)
  // Keep the singleton axis for a full reduction. This lets the indexed
  // load, negation and reduction share one iteration domain.
  let loss = log_probs.gather(-1, targets.reshape(shape)).neg()
  if reduction == Unreduced {
    loss.squeeze(axis=-1)
  } else {
    reduce_loss(loss, reduction)
  }
}

///|
/// Cross entropy from raw logits [..., classes] and integer labels [...].
pub fn cross_entropy(
  logits : Tensor,
  targets : @tensail.Indices,
  label_smoothing~ : Double = 0.0,
  reduction~ : Reduction = Mean,
) -> Tensor raise TensorError {
  guard label_smoothing >= 0 && label_smoothing <= 1 else {
    raise @tensail.InvalidArgument("label smoothing must lie in [0, 1]")
  }
  let log_probs = logits.log_softmax()
  if label_smoothing == 0.0 {
    return nll_loss(log_probs, targets, reduction~)
  }
  let hard = nll_loss(log_probs, targets, reduction=Unreduced)
  let loss = if label_smoothing == 1.0 {
    // A hard label with zero mass may have infinite loss. Avoid 0 * infinity.
    log_probs.mean(axis=-1).neg()
  } else {
    hard
    .scale(1.0 - label_smoothing)
    .sub(log_probs.mean(axis=-1).scale(label_smoothing))
  }
  reduce_loss(loss, reduction)
}

///|
/// Class-last cross entropy for finite logits and dense probability
/// targets of the same shape. Each target row should sum to one.
/// Integer labels can be passed directly to cross_entropy.
pub fn cross_entropy_probs(
  logits : Tensor,
  targets : Tensor,
  reduction~ : Reduction = Mean,
) -> Tensor raise TensorError {
  check_target(logits, targets)
  guard logits.rank() > 0 && logits.size(-1) > 0 else {
    raise @tensail.ShapeError("loss needs a nonempty class dimension")
  }
  reduce_loss(logits.log_softmax().mul(targets).sum(axis=-1).neg(), reduction)
}

///|
/// Binary cross entropy from finite logits and targets in [0, 1]. Compute
/// positive and negative tails separately to avoid losing a small residual.
pub fn binary_cross_entropy_with_logits(
  logits : Tensor,
  targets : Tensor,
  reduction~ : Reduction = Mean,
) -> Tensor raise TensorError {
  check_target(logits, targets)
  let negative = logits.softplus().mul(targets.neg().shift(1.0))
  let positive = logits.neg().softplus().mul(targets)
  reduce_loss(negative.add(positive), reduction)
}
