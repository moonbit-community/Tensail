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
