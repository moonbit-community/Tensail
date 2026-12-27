///|
using @ts {type Tensor, type TensorError}

///|
/// Policy and baseline share both hidden layers. Gradients from the two heads
/// must meet at the same graph node before the encoder is differentiated.
priv struct Agent {
  encoder : @nn.Sequential
  policy : @nn.Linear
  value : @nn.Linear
  optimizer : @optim.Optimizer
}

///|
fn actor_layers(
  inputs : Int32,
  width : Int32,
  actions : Int32,
  rng : @random.Rand,
) -> (@nn.Sequential, @nn.Linear) raise TensorError {
  let encoder = @nn.Sequential([
    @nn.Linear(inputs, width, rng~),
    @nn.Tanh,
    @nn.Linear(width, width, rng~),
    @nn.Tanh,
  ])
  (encoder, @nn.Linear(width, actions, rng~))
}

///|
fn agent(
  inputs : Int32,
  width : Int32,
  actions : Int32,
  rng : @random.Rand,
) -> Agent raise TensorError {
  let (encoder, policy) = actor_layers(inputs, width, actions, rng)
  let value = @nn.Linear(width, 1, rng~)
  let params = encoder.parameters() + policy.parameters() + value.parameters()
  let optimizer = @optim.adam(params, lr=0.001, eps=1.0e-5)
  { encoder, policy, value, optimizer, }
}

///|
fn Agent::forward(
  self : Agent,
  x : Tensor,
  mode : @nn.Mode,
) -> (@dist.Categorical, Tensor) raise TensorError {
  let hidden = self.encoder.forward(x, mode)
  (
    @dist.Categorical(self.policy.forward(hidden, mode)),
    self.value.forward(hidden, mode),
  )
}

///|
priv struct Batch {
  observations : Tensor
  actions : @ts.Indices
  old_logp : Tensor
  advantages : Tensor
  returns : Tensor
}

///|
fn Agent::loss(self : Agent, batch : Batch) -> Tensor raise TensorError {
  let (policy_dist, values) = self.forward(batch.observations, Train)
  let chosen = policy_dist.log_prob(batch.actions).unsqueeze(-1)
  let ratio = chosen.sub(batch.old_logp).exp()
  let plain = ratio.mul(batch.advantages)
  let clipped = ratio.clamp(0.8, 1.2).mul(batch.advantages)
  let policy = plain.minimum(clipped).mean().neg()
  let value = @nn.mse_loss(values, batch.returns).scale(0.5)
  let entropy = policy_dist.entropy().mean()
  policy.add(value).sub(entropy.scale(0.01))
}

///|
fn Agent::update(
  self : Agent,
  batch : Batch,
) -> @optim.StepStats raise TensorError {
  let gradients = self.loss(batch).backward()
  self.optimizer.step(gradients, max_norm=0.5)
}
