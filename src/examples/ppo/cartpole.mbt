///|
/// CartPole-v1 physical parameters and explicit Euler step. State is kept in
/// Double, observations use Float32, and the time limit is separate from failure.
/// See https://gymnasium.farama.org/environments/classic_control/cart_pole/
priv struct State {
  position : Double
  velocity : Double
  angle : Double
  angular_velocity : Double
  elapsed : Int32
}

///|
const HORIZON = 500

///|
fn reset(rng : @random.Rand) -> State {
  fn small() {
    0.1 * rng.double() - 0.05
  }
  {
    position: small(),
    velocity: small(),
    angle: small(),
    angular_velocity: small(),
    elapsed: 0,
  }
}

///|
fn State::observe(self : State) -> Array[Double] {
  [self.position, self.velocity, self.angle, self.angular_velocity]
}

///|
fn State::advance(self : State, action : Int32) -> State {
  let dt = 0.02
  let force = if action == 0 { -10.0 } else { 10.0 }
  let s = @math.sin(self.angle)
  let c = @math.cos(self.angle)
  let omega = self.angular_velocity
  let drive = (force + 0.05 * omega * omega * s) / 1.1
  let angular_acceleration = (9.8 * s - drive * c) /
    (0.5 * (4.0 / 3.0 - c * c / 11.0))
  let acceleration = drive - angular_acceleration * c / 22.0
  {
    position: self.position + dt * self.velocity,
    velocity: self.velocity + dt * acceleration,
    angle: self.angle + dt * omega,
    angular_velocity: omega + dt * angular_acceleration,
    elapsed: self.elapsed + 1,
  }
}

///|
fn State::failed(self : State) -> Bool {
  self.position.abs() > 2.4 || self.angle.abs() > @math.PI / 15.0
}

///|
fn evaluate(
  actor : @nn.Sequential,
  episodes : Int32,
  seed~ : UInt64 = 2026UL,
) -> Double raise TensorError {
  let rng = @ts.generator(seed)
  let mut total = 0
  for _ in 0..<episodes {
    let mut state = reset(rng)
    while !state.failed() && state.elapsed < HORIZON {
      let logits = actor.forward(@ts.tensor(state.observe(), [1, 4]), Eval)
      state = state.advance(logits.argmax(axis=-1).at([0]))
    }
    total += state.elapsed
  }
  total.to_double() / episodes.to_double()
}
