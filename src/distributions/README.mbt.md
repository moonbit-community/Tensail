# Policy distributions

Import `"ZSeanYves/tensail" @ts` and
`"ZSeanYves/tensail/distributions"`. Logarithms are natural.

## Discrete actions

`Categorical` accepts logits in the last dimension. A true mask bit
allows that action. Every row must have at least one valid outcome.

```mbt check
///|
test "a policy gradient with an action mask" {
  let logits = @ts.tensor([0, 100, 1, 2, 0, 0], [2, 3]).track()
  let mask = @ts.mask([true, false, true], [3])
  let policy = @distributions.Categorical(logits, mask~)
  let actions = policy.sample(rng=@ts.generator(9UL))
  let advantage = @ts.tensor([1, -0.25], [2])
  let loss = policy.log_prob(actions).mul(advantage).mean().neg()
  let g = loss.backward().get(logits)
  assert_eq(g.select(1, 1).to_array(), [0, 0])
}
```

## Continuous actions

`Normal` takes means and positive standard deviations. `sample` is detached.
`rsample` is differentiable. For actions in the range of tanh,
`rsample_tanh` computes the change-of-variables correction before saturation.
Sum over independent action dimensions to get the joint log density.

```mbt check
///|
test "differentiable bounded actions" {
  let mean = @ts.zeros([4, 2], requires_grad=true)
  let log_std = @ts.zeros([2], requires_grad=true)
  let pi = @distributions.Normal(mean, log_std.exp())
  let (action, logp) = pi.rsample_tanh(rng=@ts.generator(81UL))
  let joint = logp.sum(axis=-1)
  assert_eq(action.shape(), [4, 2])
  assert_eq(joint.shape(), [4])
  let grads = joint.mean().backward()
  assert_true(grads.get(log_std).all_finite())
}
```
