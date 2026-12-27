///|
fn check_near(x : @ts.Tensor, expected : ArrayView[Double]) -> Unit raise {
  assert_eq(x.numel(), expected.length())
  for i, v in x.to_array() {
    assert_true(
      (v - expected[i]).abs() < 1.0e-6,
      msg="value \{i}: \{v} vs \{expected[i]}",
    )
  }
}

///|
fn[T] rejected(f : () -> T raise @ts.TensorError) -> Bool {
  try {
    ignore(f())
    false
  } catch {
    _ => true
  }
}

///|
test "categorical masks, integer draws, broadcast log probabilities and gradients" {
  let logits = @ts.tensor([0, 9, 0, 0, 1, 0], [2, 3], requires_grad=true)
  let mask = @ts.mask([true, false, true, true, false, false], [2, 3])
  let dist = @distributions.Categorical(logits, mask~)
  assert_eq(dist.mode().to_array(), [0, 0])
  let draws = dist.sample(rng=@ts.generator(55UL))
  assert_eq(draws.shape(), [2])
  assert_true(draws.at([0]) != 1 && draws.at([1]) == 0)
  check_near(dist.entropy(), [0.69314718056, 0])
  let lp = dist.log_prob(@ts.indices([0], []))
  check_near(lp, [-0.69314718056, 0])
  check_near(lp.sum().backward().get(logits), [0.5, 0, -0.5, 0, 0, 0])
  assert_true(dist.entropy().sum().backward().get(logits).all_finite())
  assert_eq(dist.log_prob(@ts.indices([0, 1, 2], [3, 1])).shape(), [3, 2])
  assert_true(
    rejected(() => {
      @distributions.Categorical(logits, mask=@ts.mask([false], []))
    }),
  )
  assert_true(
    rejected(() => @distributions.Categorical(@ts.full([2], @double.infinity))),
  )
  assert_true(rejected(() => dist.log_prob(@ts.indices([3], []))))
}

///|
test "categorical divergence handles zero mass and disjoint supports" {
  let p = @distributions.Categorical(@ts.tensor([0, -1000], [2]))
  let q = @distributions.Categorical(@ts.tensor([0, @double.neg_infinity], [2]))
  let r = @distributions.Categorical(@ts.zeros([2]))
  assert_true(p.kl_divergence(q).item().is_inf())
  assert_eq(q.kl_divergence(q).item(), 0)
  check_near(q.kl_divergence(r), [0.69314718056])
}

///|
test "Gaussian log density, entropy, KL and pathwise gradients" {
  let mu = @ts.tensor([1, 2], [2], dtype=F64, requires_grad=true)
  let sigma = @ts.scalar(2, dtype=F64, requires_grad=true)
  let p = @distributions.Normal(mu, sigma)
  let q = @distributions.Normal(
    @ts.scalar(0, dtype=F64),
    @ts.scalar(1, dtype=F64),
  )
  let obs = @ts.tensor([3, 2], [2], dtype=F64)
  check_near(p.log_prob(obs), [-2.11208571376, -1.61208571376])
  check_near(p.entropy(), [2.11208571376, 2.11208571376])
  check_near(p.kl_divergence(q), [1.30685281944, 2.80685281944])
  let draw = p.sample(rng=@ts.generator(3UL))
  let tracked = p.rsample(rng=@ts.generator(3UL))
  assert_false(draw.requires_grad())
  assert_eq(draw.to_array(), tracked.to_array())
  let grad = tracked.sum().backward()
  assert_eq(grad.get(mu).to_array(), [1, 1])
  check_near(grad.get(sigma), [(draw.sum().item() - 3) / 2])
  assert_true(
    rejected(() => @distributions.Normal(mu, @ts.scalar(0, dtype=F64))),
  )
}

///|
test "tanh correction stays finite for saturated continuous actions" {
  let mu = @ts.tensor([-100, 0, 100], [3], requires_grad=true)
  let p = @distributions.Normal(mu, @ts.scalar(0.5))
  let (x, logp) = p.rsample_tanh(rng=@ts.generator(123UL))
  assert_eq(x.at([0]), -1)
  assert_eq(x.at([2]), 1)
  assert_true(logp.all_finite())
  let grads = logp.sum().backward()
  check_near(grads.get(mu), x.scale(2).to_array())
  let z = p.rsample(rng=@ts.generator(123UL))
  let direct = p.log_prob(z).sub(x.square().neg().log1p())
  check_near(logp.select(0, 1), [direct.at([1])])
}
