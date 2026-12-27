///|
const LOG_SQRT_2PI : Double = 0.9189385332046727

///|
const LOG_TWO : Double = 0.6931471805599453

///|
/// Independent scalar Gaussian distributions. Sum log_prob over the action
/// axis for the joint log density of a diagonal Gaussian policy.
pub struct Normal {
  loc : Tensor
  scale : Tensor
}

///|
/// Broadcast means and strictly positive standard deviations to a common shape.
pub fn Normal::Normal(loc : Tensor, scale : Tensor) -> Normal raise TensorError {
  guard loc.dtype() == scale.dtype() else {
    raise @ts.DTypeError("normal parameters must have equal precision")
  }
  guard loc.all_finite() &&
    scale.all_finite() &&
    scale.gt(@ts.scalar(0, dtype=scale.dtype())).all() else {
    raise @ts.InvalidArgument(
      "expected finite means and positive finite scales",
    )
  }
  let shape = @ts.broadcast_shapes(loc.shape(), scale.shape())
  { loc: loc.broadcast_to(shape), scale: scale.broadcast_to(shape), }
}

///|
fn Normal::noise(
  self : Normal,
  rng : @random.Rand?,
) -> Tensor raise TensorError {
  @ts.randn(self.loc.shape(), dtype=self.loc.dtype(), rng?)
}

///|
/// Independent draws with no gradient history.
pub fn Normal::sample(
  self : Normal,
  rng? : @random.Rand,
) -> Tensor raise TensorError {
  self.loc.detach().add(self.scale.detach().mul(self.noise(rng)))
}

///|
/// Reparameterized draws retain derivatives with respect to means and scales.
pub fn Normal::rsample(
  self : Normal,
  rng? : @random.Rand,
) -> Tensor raise TensorError {
  self.loc.add(self.scale.mul(self.noise(rng)))
}

///|
fn Normal::density(
  self : Normal,
  standard : Tensor,
) -> Tensor raise TensorError {
  standard.square().scale(-0.5).sub(self.scale.log()).shift(-LOG_SQRT_2PI)
}

///|
/// Log probability density per scalar.
pub fn Normal::log_prob(
  self : Normal,
  value : Tensor,
) -> Tensor raise TensorError {
  self.density(value.sub(self.loc).div(self.scale))
}

///|
/// Return a tanh-squashed reparameterized sample and its corrected log density.
/// Compute the Jacobian from the unconstrained samples to avoid log(1 - 1)
/// after tanh saturates in floating point.
pub fn Normal::rsample_tanh(
  self : Normal,
  rng? : @random.Rand,
) -> (Tensor, Tensor) raise TensorError {
  let noise = self.noise(rng)
  let raw = self.loc.add(self.scale.mul(noise))
  let magnitude = raw.abs()
  let correction = magnitude
    .add(magnitude.scale(-2).softplus())
    .shift(-LOG_TWO)
    .scale(2)
  (raw.tanh(), self.density(noise).add(correction))
}

///|
/// Differential entropy in nats per scalar.
pub fn Normal::entropy(self : Normal) -> Tensor {
  self.scale.log().shift(0.5 + LOG_SQRT_2PI)
}

///|
/// Elementwise KL(self || other) with batch broadcasting.
pub fn Normal::kl_divergence(
  self : Normal,
  other : Normal,
) -> Tensor raise TensorError {
  let ratio = self.scale.div(other.scale)
  let shift = self.loc.sub(other.loc).div(other.scale)
  ratio
  .square()
  .add(shift.square())
  .shift(-1)
  .scale(0.5)
  .add(other.scale.log().sub(self.scale.log()))
}
