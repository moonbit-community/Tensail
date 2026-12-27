# Training and resuming

Import `"ZSeanYves/tensail"`, `"ZSeanYves/tensail/nn"` and
`"ZSeanYves/tensail/optim"`. Choose `sgd` (optional momentum or Nesterov),
`adam` (coupled L2) or `adamw` (decoupled weight decay).

```mbt check
///|
test "fit a slope and resume from a checkpoint" {
  let model = @nn.Linear(1, 1, bias=false, rng=@tensail.generator(42UL))
  let optimizer = @optim.sgd(model.parameters(), lr=0.1)
  let x = @tensail.tensor([1, 2], [2, 1])
  let y = x.scale(3)
  for _ in 0..<24 {
    let loss = @nn.mse_loss(model.forward(x, Train), y)
    ignore(optimizer.step(loss.backward(), max_norm=10))
  }
  let bytes = optimizer.checkpoint()
  let other = @nn.Linear(1, 1, bias=false, rng=@tensail.generator(99UL))
  let restored = @optim.restore(other.parameters(), bytes)
  assert_eq(restored.step_count(), 24)
  assert_true(other.forward(x, Eval).sub(y).norm_value() < 1.0e-5)
}
```

A step consumes one gradient per **current** leaf. It reports the pre-clip
global L2 norm, clip scale and step number. Clipping comes before decay.
Missing, stale or nonfinite gradients fail the whole update. Successful
updates replace leaves. Forward tensors from older steps remain valid.

To accumulate gradients, evaluate several losses before a step and combine
their `Gradients` with `add`. Weight each loss by its share of the total
batch when accumulating micro-batch means.

A checkpoint contains parameter values, step, current learning rate,
hyperparameters and optimizer slots. Restore onto the same architecture
and parameter **order**. Dimensions and types are checked, but equally
shaped parameters in a different order cannot be distinguished. Save RNG,
data-loader position, learning-rate schedule and environment state separately.

## Mixed precision training

For compact F16 or BF16 parameters the optimizer maintains Float32 master
weights and moments. Small changes can accumulate even when a single step
cannot change the visible value. A parameter replacement rebases its
master. Reset the optimizer when unrelated weights also need fresh moments.

For eager training, call `optimizer.enable_loss_scaling()` once, then use
`optimizer.backward_step(loss)` with a Float32 loss. The scale starts at
65536 by default, halves on nonfinite gradients and doubles after 2000
consecutive successful updates. A skipped step returns `None` and keeps
the weights, moments and step counter unchanged. The scaler and compact
masters are part of the checkpoint.

For a compiled loss, make the scale the final input. Reuse the plan when
the scale changes and pass only the returned gradients to `step_tensors`.

```mbt check
///|
test "dynamic mixed training with a runtime scalar seed" {
  let w = @nn.Parameter(@tensail.zeros([1, 1]))
  let opt = @optim.sgd([w], lr=0.25)
  opt.enable_loss_scaling(initial=128, growth_interval=8)
  let train = @tensail.DynamicPlan::capture(
      [[Symbol("n"), Fixed(1)], [Fixed(1), Fixed(1)]],
      xs => [xs[0].matmul(xs[1]).shift(-2.0).square().mean()],
    )
    .with_gradients([1], seed=[])
    .autocast(F16)
  for i in 0..<12 {
    let x = @tensail.ones([1 + i % 2, 1])
    let scale = @tensail.scalar(opt.loss_scale().unwrap())
    let out = train.run([x, w.value(), scale])
    let step = opt.step_tensors(out[1:], scaled=true)
    assert_true(step is Some(_))
  }
  assert_eq(train.stats().misses, 2L)
  assert_true((w.value().item() - 2.0).abs() < 0.002)
}
```

`step_tensors` binds gradients by position and checks shape and precision.
Explicit arrays carry no leaf identity. Bind each gradient to the parameter that
produced it and finish the step before rebinding. Use `scaled=true` only
when the current scale was supplied to the VJP. Gradients are unscaled
before norm measurement and clipping. The ordinary `step` API continues
to require current leaf identities and rejects nonfinite input.
