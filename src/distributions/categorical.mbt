///|
using @ts {type Tensor, type TensorError, type Indices}

///|
/// One categorical distribution per final-axis vector. Log probabilities
/// for excluded categories are -∞.
pub struct Categorical {
  log_probs : Tensor
}

///|
/// Normalize logits. True mask entries are allowed. Every distribution must
/// have at least one finite allowed logit and no allowed NaN or +∞.
pub fn Categorical::Categorical(
  logits : Tensor,
  mask? : @ts.Mask,
) -> Categorical raise TensorError {
  guard logits.rank() > 0 && logits.size(-1) > 0 else {
    raise @ts.ShapeError("categorical distribution needs at least one class")
  }
  let scores = match mask {
    None => logits
    Some(m) =>
      logits.masked_fill(
        m.broadcast_to(logits.shape()).invert(),
        @double.neg_infinity,
      )
  }
  let log_probs = scores.log_softmax()
  if !log_probs.all_finite() && !log_probs.detach().max(axis=-1).all_finite() {
    raise @ts.InvalidArgument("no valid categorical probabilities")
  }
  { log_probs, }
}

///|
/// Batch shape, excluding the class axis.
pub fn Categorical::batch_shape(self : Categorical) -> Array[Int32] {
  let shape = self.log_probs.shape()
  ignore(shape.pop())
  shape
}

///|
/// Draw one integer action per batch position, detached from the graph.
pub fn Categorical::sample(
  self : Categorical,
  rng? : @random.Rand,
) -> Indices raise TensorError {
  self.log_probs.detach().exp().multinomial(1, rng?).reshape(self.batch_shape())
}

///|
/// Most likely class at each batch position. The first class wins ties.
pub fn Categorical::mode(self : Categorical) -> Indices raise TensorError {
  self.log_probs.argmax(axis=-1)
}

///|
/// Gather differentiable log probabilities. Index and batch shapes broadcast.
pub fn Categorical::log_prob(
  self : Categorical,
  values : Indices,
) -> Tensor raise TensorError {
  let shape = @ts.broadcast_shapes(self.batch_shape(), values.shape())
  let scores = self.log_probs.broadcast_to(shape + [self.log_probs.size(-1)])
  let indices = values.broadcast_to(shape).reshape(shape + [1])
  scores.gather(-1, indices).squeeze(axis=-1)
}

///|
/// Entropy in nats, using 0 log(0) = 0.
pub fn Categorical::entropy(self : Categorical) -> Tensor raise TensorError {
  let lp = self.log_probs
  let finite = if lp.all_finite() {
    lp
  } else {
    lp.masked_fill(lp.is_finite().invert(), 0)
  }
  lp.exp().mul(finite).sum(axis=-1).neg()
}

///|
/// KL(self || other), in nats. Positive mass outside the other support yields +∞.
pub fn Categorical::kl_divergence(
  self : Categorical,
  other : Categorical,
) -> Tensor raise TensorError {
  guard self.log_probs.size(-1) == other.log_probs.size(-1) else {
    raise @ts.ShapeError("category counts must match")
  }
  let p = self.log_probs.exp()
  let ratio = self.log_probs.sub(other.log_probs)
  let support = self.log_probs.is_finite()
  let mismatch = support.logical_and(other.log_probs.is_finite().invert())
  let safe = ratio.masked_fill(support.invert().logical_or(mismatch), 0)
  p.mul(safe).masked_fill(mismatch, @double.infinity).sum(axis=-1)
}
