///|
test "dropout in flight matches keyed host VJPs, rolls back a failed run and resumes a checkpoint" {
  guard @tensail.metal_metrics() is Some(_) else { return }
  let drop = @nn.Dropout(0.5, rng=@tensail.generator(991UL))
  let key = @tensail.RandomKey(0xffaa777788889999UL, counter=0xfffffffeUL)
  let p = @nn.Parameter(@tensail.ones([37]))
  let opt = @optim.sgd([p], lr=0.25)
  fn loss(
    xs : Array[@tensail.Tensor],
  ) -> @tensail.Tensor raise @tensail.TensorError {
    drop.forward(p.value().mul(xs[0]), Train).sum()
  }
  let spec = [[@tensail.Symbol("B"), Fixed(37)]]
  let trainer = opt.metal(spec, loss, key~)
  let a = @tensail.ones([1, 37])
  let b = @tensail.ones([3, 37])
  let batch = [a, b, a, a, b]
  let device = batch.map(x => [x.to_metal()])
  let before = @tensail.metal_metrics().unwrap()
  let result = trainer.run(device)
  let after = @tensail.metal_metrics().unwrap()
  assert_eq(after.uploaded_bytes, before.uploaded_bytes)
  assert_eq(after.downloaded_bytes - before.downloaded_bytes, 32L)
  assert_eq(after.submissions - before.submissions, 5L)
  let mut k = key
  let mut w = p.value(mode=Eval)
  for i, x in batch {
    let plan = @tensail.capture([w, x], xs => {
      [xs[0].mul(xs[1]).dropout(0.5).sum()]
    }).with_gradients([0])
    let host = plan.run([w, x], key=k)
    if i == 4 {
      assert_eq(host[0].item(), result.loss)
    }
    w = w.sub(host[1].scale(0.25))
    k = k.advance()
  }
  assert_eq(trainer.parameters()[0].download().to_array(), w.to_array())
  assert_eq(trainer.random_key(), Some(k))
  let bad = @tensail.ones([1, 37]).scale(0.0 / 0.0).to_metal()
  let failed = try {
    ignore(trainer.run([device[0], [bad], device[1]]))
    false
  } catch {
    @tensail.GradientError(_) => true
    e => raise e
  }
  assert_true(failed)
  assert_eq(trainer.random_key(), Some(k))
  assert_eq(trainer.step_count(), 5)
  trainer.sync()
  let checkpoint = opt.checkpoint()
  let expected = trainer.step(device[1])
  let snapshot = trainer.parameters()[0].download()
  let resumed = @optim.restore([p], checkpoint).metal(spec, loss)
  assert_eq(resumed.random_key(), Some(k))
  assert_eq(resumed.step(device[1]).loss, expected.loss)
  assert_eq(resumed.parameters()[0].download().to_array(), snapshot.to_array())
}

///|
test "overflow consumes one stochastic batch but a missing key never submits it" {
  guard @tensail.metal_compact_available() else { return }
  let p = @nn.Parameter(@tensail.zeros([1, 1]))
  let opt = @optim.sgd([p], lr=0.1)
  opt.enable_loss_scaling(initial=32768)
  fn loss(
    xs : Array[@tensail.Tensor],
  ) -> @tensail.Tensor raise @tensail.TensorError {
    xs[0].matmul(p.value()).shift(-2).square().mean().add(@tensail.rand([]))
  }
  let spec = [[@tensail.Fixed(1), Fixed(1)]]
  let x = [@tensail.ones([1, 1]).to_metal()]
  let unkeyed = opt.metal(spec, loss)
  let before = @tensail.metal_metrics().unwrap()
  let failed = try {
    ignore(unkeyed.step(x))
    false
  } catch {
    @tensail.InvalidArgument(_) => true
    e => raise e
  }
  assert_true(failed)
  assert_eq(@tensail.metal_metrics().unwrap().submissions, before.submissions)
  let key = @tensail.RandomKey(75UL)
  let trainer = opt.metal(spec, loss, autocast=F16, key~)
  assert_true(trainer.step(x).update is None)
  assert_eq(trainer.step_count(), 0)
  assert_eq(trainer.random_key(), Some(key.advance()))
  trainer.sync()
  let resumed = @optim.restore([p], opt.checkpoint()).metal(
    spec,
    loss,
    autocast=F16,
  )
  assert_eq(resumed.random_key(), Some(key.advance()))
  assert_true(resumed.step(x).update is None)
  assert_true(resumed.step(x).update is Some(_))
  assert_eq(resumed.random_key(), Some(key.advance(by=3UL)))
}
