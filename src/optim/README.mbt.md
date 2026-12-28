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

## Resident Metal training

Build and load the [optional macOS plugin](../../docs/backends.md).
Start with Float32 parameters. The optimizer binds their current leaves by
identity, including shared weights. Capture a scalar loss that reads those
leaves inside the callback. Each input in the shape contract corresponds to
one data tensor. Pass `autocast=F16` or `autocast=BF16` to narrow matrix and convolution
operands in both directions, keeping master weights and moments in Float32.
Nonzero optimizer coefficients and the initial loss scale must round to
normal Float32 values. Metal can flush subnormal inputs and results to zero.

```mbt check
///|
test "train a classifier without moving gradients back to the host" {
  guard @tensail.metal_metrics() is Some(_) else { return }
  let rng = @tensail.generator(42UL)
  let model = @nn.Sequential([
    @nn.Linear(2, 8, rng~),
    @nn.Tanh,
    @nn.Linear(8, 2, rng~),
  ])
  let opt = @optim.adamw(model.parameters(), lr=0.05)
  opt.enable_loss_scaling(initial=128)
  let trainer = opt.metal_indexed(
    [[Symbol("B"), Fixed(2)]],
    [[Symbol("B")]],
    (xs, ids) => @nn.cross_entropy(model.forward(xs[0], Train), ids[0]),
    max_norm=1.0,
    autocast=F16,
  )
  let x = @tensail.tensor([0, 0, 0, 1, 1, 0, 1, 1], [4, 2])
  let labels = @tensail.indices([0, 1, 1, 0], [4])
  let batch = [x.to_metal()]
  let targets = [labels.to_metal()]
  let first = trainer.step(batch, indices=targets)
  let last = trainer.run(
    Array::make(99, batch),
    indices=Array::make(99, targets),
  )
  assert_true(last.loss < first.loss * 0.1)
  assert_eq(trainer.step_count(), 100)
  // Evaluate the latest device weights before publishing the host model.
  let eval = @nn.compile(model, [Symbol("B"), Fixed(2)])
  let predict = eval.prepare(x).metal()
  let scores = predict.run([batch[0]] + trainer.parameters())[0]
  assert_eq(scores.argmax(axis=-1).download().to_array(), labels.to_array())
  trainer.sync()
  assert_eq(opt.step_count(), 100)
  let logits = model.forward(x, Eval)
  assert_eq(logits.argmax(axis=-1).to_array(), labels.to_array())
  let checkpoint = opt.checkpoint()
  assert_true(checkpoint.length() > 0)
}
```

- The callback runs once per new shape on host samples. Use pure tensor
  operations and branch only on shapes. Keep the network structure fixed.
  A missing parameter gradient is an error. Use `metal` for floating
  inputs only. The two contracts in `metal_indexed` describe floating
  data and integer grids respectively. For an embedding trained on
  tokens and class IDs alone, pass `[]` as the first contract and one
  empty data array per batch. Arbitrary host reads remain unsupported.
- Supply `key=@tensail.RandomKey(seed)` when capturing active dropout,
  `rand` or `randn`. The trainer advances its key once per stochastic
  batch, even on a scaled overflow. Hard failures roll back the key.
  `trainer.random_key()` reports the next key.
- `step(batch)` runs once. `run(batches)` accepts a nonempty group, possibly
  with different batch sizes. It queues one command buffer per batch and
  reads a single 32-byte report at the end. Both return the last batch's
  loss **before** its update. Each successful update increments
  `trainer.step_count()`. If scaled gradients overflow, only that batch is
  skipped and the GPU adjusts the scale. `update` is `None` when the last
  batch was skipped. Other errors roll back the entire call.
- Use `trainer.parameters()` to obtain device snapshots for another plan.
  The example passes them to a Float32 evaluation plan with the same
  parameter order as the optimizer. Only predicted class IDs are downloaded.
  Use `trainer.stats()` to inspect the shape cache. A learning rate change
  via `opt.set_learning_rate(...)` takes effect at the next call.
- Call **`trainer.sync()` before host evaluation or checkpointing**. It
  publishes weights, moments, the scaler, key and step count to the original
  objects. Until then the host optimizer and model retain the previous
  snapshot. A host update, external parameter assignment or scaler change
  invalidates the session. After restoring a checkpoint, call `metal` or
  `metal_indexed` on the restored optimizer. Leave out `key` to continue
  its saved sequence. An explicit key replaces it for the new session.
