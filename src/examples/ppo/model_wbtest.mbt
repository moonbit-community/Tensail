///|
fn training_batch(
  size : Int32,
  inputs : Int32,
  actions : Int32,
  net : Agent,
) -> Batch raise TensorError {
  let rng = @ts.generator(99UL)
  let observations = @ts.randn([size, inputs], rng~)
  let ids = @ts.indices(Array::makei(size, i => i % actions), [size])
  let (policy, _) = net.forward(observations, Eval)
  let advantages = @ts.randn([size, 1], rng~)
  let returns = @ts.randn([size, 1], rng~)
  {
    observations,
    actions: ids,
    old_logp: policy.log_prob(ids).unsqueeze(-1),
    advantages,
    returns,
  }
}

///|
test "PPO loss trains both heads and the shared trunk" {
  let net = agent(4, 8, 2, @ts.generator(23UL))
  let data = training_batch(16, 4, 2, net)
  let loss = net.loss(data)
  let g = loss.backward()
  assert_false(data.old_logp.requires_grad())
  for
    p in net.encoder.parameters() +
    net.policy.parameters() +
    net.value.parameters() {
    assert_true(g.get(p.value()).norm_value() > 0.0)
  }
  let stats = net.update(data)
  assert_eq(stats.step, 1)
  assert_true(stats.clip_scale <= 1.0 && stats.clip_scale > 0.0)
  assert_true(net.loss(data).item() < loss.item())
}

///|
test "PPO inference and complete optimizer step" (bench : @bench.T) {
  for (size, inputs, width, actions) in [(64, 4, 64, 2), (256, 24, 256, 6)] {
    let net = try! agent(inputs, width, actions, @ts.generator(23UL))
    let batch = try! training_batch(size, inputs, actions, net)
    let one = try! batch.observations.narrow(0, 0, 1)
    bench.bench(name="inference B1 H\{width}", () => {
      bench.keep(try! net.forward(one, Eval))
    })
    bench.bench(name="inference B\{size} H\{width}", () => {
      bench.keep(try! net.forward(batch.observations, Eval))
    })
    bench.bench(name="PPO step B\{size} H\{width}", () => {
      bench.keep(try! net.update(batch))
    })
  }
}

///|
test "GAE distinguishes time limits from failures and stops across resets" {
  fn sample(value : Double, boundary : Double?) -> Sample {
    { observation: [], action: 0, logp: 0.0, value, boundary, }
  }
  let values = advantages([
    sample(0.2, None),
    sample(0.3, Some(0.0)),
    sample(0.4, Some(0.5)),
    sample(0.9, Some(0.0)),
  ])
  assert_true(values[0].is_close(0.1 + 0.99 * 0.3 - 0.2 + 0.99 * 0.95 * -0.2))
  assert_true(values[1].is_close(-0.2))
  assert_true(values[2].is_close(0.1 + 0.99 * 0.5 - 0.4))
  assert_true(values[3].is_close(-0.8))
}

///|
/// Gymnasium 1.4.0 CartPole-v1 unwrapped state after [1, 1, 0, 0, 1].
test "CartPole dynamics match Gymnasium and count strict episode boundaries" {
  let initial : State = {
    position: 0.0125,
    velocity: -0.3,
    angle: 0.025,
    angular_velocity: 0.07,
    elapsed: 0,
  }
  let mut state = initial
  for action in [1, 1, 0, 0, 1] {
    state = state.advance(action)
  }
  let expected = [
    -0.001958458320508813, -0.10622592416110763, 0.010082637984009171, -0.19298428187680183,
  ]
  for i, x in state.observe() {
    assert_true((x - expected[i]).abs() < 1.0e-12)
  }
  assert_eq(state.elapsed, 5)
  assert_false({ ..state, position: 2.4, angle: @math.PI / 15.0, }.failed())
  assert_true({ ..state, position: -2.4001, }.failed())
  assert_true({ ..state, angle: 0.21, }.failed())
}

///|
test "a rollout bootstraps time limits, resets failures and supplies an optimizer batch" {
  let rng = @ts.generator(5UL)
  let net = agent(4, 8, 2, rng)
  let start = { ..reset(rng), elapsed: HORIZON - 1, }
  let (samples, _) = net.collect(start, 32, rng)
  let final_obs = start.advance(samples[0].action).observe()
  let (_, bootstrap) = net.forward(@ts.tensor(final_obs, [1, 4]), Eval)
  assert_eq(samples[0].boundary, Some(bootstrap.item()))
  let failed = { ..start, position: 2.399, velocity: 1.0, }
  let (end, next) = net.collect(failed, 1, rng)
  assert_eq(end[0].boundary, Some(0.0))
  assert_eq(next.elapsed, 0)
  let batch = minibatch(
    samples,
    advantages(samples),
    rng.permutation(length=32),
  )
  assert_eq(batch.observations.shape(), [32, 4])
  let stats = net.update(batch)
  assert_eq(stats.step, 1)
  assert_true(stats.grad_norm > 0 && stats.grad_norm.is_finite())
  let score = evaluate(@nn.Sequential([net.encoder, net.policy]), 2)
  assert_true(score >= 1 && score <= 500)
}

///|
#cfg(target="native")
test "a trained actor round-trips without critic state and rejects incompatible files" {
  let net = agent(4, WIDTH, 2, @ts.generator(9UL))
  let batch = training_batch(8, 4, 2, net)
  let actor = @nn.Sequential([net.encoder, net.policy])
  ignore(net.update(batch))
  let bytes = encode_actor(actor)
  let restored = decode_actor(bytes)
  let reference = actor.forward(batch.observations, Eval)
  let logits = restored.forward(batch.observations, Eval)
  assert_eq(logits.to_array(), reference.to_array())
  assert_false(logits.requires_grad())
  let weights = @safetensors.decode(bytes).tensors
  assert_eq(weights.length(), 6)
  fn rejection() -> Error raise {
    let invalid = @safetensors.encode(weights)
    ignore(decode_actor(invalid)) catch {
      error => return error
    }
    fail("incompatible actor was accepted")
  }
  weights.remove("4.bias")
  assert_true(rejection() is @ts.InvalidArgument(_))
  weights["4.bias"] = @ts.zeros([3])
  assert_true(rejection() is @ts.ShapeError(_))
  weights["4.bias"] = @ts.ones([2], dtype=F64)
  assert_true(rejection() is @ts.DTypeError(_))
  weights["4.bias"] = @ts.zeros([2]).log()
  assert_true(rejection() is @ts.InvalidArgument(_))
}
