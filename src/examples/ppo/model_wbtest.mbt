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
