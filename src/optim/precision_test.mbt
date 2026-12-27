///|
test "master weights accumulate tiny steps and survive a restart halfway between bins" {
  for (dtype, lr) in [(@tensail.F16, 1.0 / 8192.0), (BF16, 1.0 / 1024.0)] {
    let p = @nn.Parameter(@tensail.scalar(1, dtype~))
    let opt = @optim.sgd([p], lr~)
    opt.enable_loss_scaling(initial=32, growth_interval=3)
    for _ in 0..<2 {
      assert_true(opt.backward_step(p.value().cast(F32)) is Some(_))
      assert_eq(p.value().item(), 1.0)
    }
    let file = opt.checkpoint()
    let tensors = @safetensors.decode(file).tensors
    assert_eq(tensors["param.0"].dtype(), dtype)
    assert_eq(tensors["master.0"].dtype(), F32)
    assert_eq(tensors["master.0"].item(), 1.0 - 2 * lr)
    let q = @nn.Parameter(@tensail.scalar(0, dtype~))
    let restored = @optim.restore([q], file)
    ignore(restored.backward_step(q.value().cast(F32)))
    ignore(opt.backward_step(p.value().cast(F32)))
    assert_eq(restored.loss_scale(), Some(64.0))
    assert_eq(opt.loss_scale(), restored.loss_scale())
    assert_eq(q.value().item(), 1.0 - 4 * lr)
    assert_eq(q.value().item(), p.value().item())
    // The model can be replaced independently. Never reuse a stale master.
    q.assign(@tensail.scalar(2, dtype~))
    ignore(restored.step(q.value().backward()))
    let actual = @safetensors.decode(restored.checkpoint())
    assert_eq(actual.tensors["master.0"].item(), 2.0 - lr)
  }
}

///|
test "unscale before clipping, overflow preserves both Adam slots, weights and count" {
  let p = @nn.Parameter(@tensail.scalar(1, dtype=F16))
  let q = @nn.Parameter(@tensail.scalar(2))
  let opt = @optim.adamw([p, q], lr=0.001)
  assert_eq(opt.loss_scale(), None)
  opt.enable_loss_scaling(initial=64, growth_interval=2)
  let loss = p.value().cast(F32).scale(3).add(q.value().scale(4))
  let stats = opt.backward_step(loss, max_norm=2.0).unwrap()
  assert_eq(stats.grad_norm, 5.0)
  assert_true((stats.clip_scale - 0.4).abs() < 1.0e-6)
  let before = @safetensors.decode(opt.checkpoint())
  assert_eq(before.tensors["first.0"].dtype(), F32)
  assert_eq(before.tensors["second.0"].dtype(), F32)
  let valid = p.value().cast(F32).add(q.value()).backward()
  let unsafe_loss = p.value().cast(F32).scale(2048).add(q.value())
  assert_true(opt.backward_step(unsafe_loss) is None)
  assert_eq(opt.step_count(), 1)
  assert_eq(opt.loss_scale(), Some(32.0))
  let after = @safetensors.decode(opt.checkpoint())
  for name, x in before.tensors {
    assert_eq(x.to_array(), after.tensors[name].to_array())
  }
  assert_eq(valid.get(p.value()).item(), 1)
  assert_eq(valid.get(q.value()).item(), 1)
  assert_true(rejected(() => opt.backward_step(p.value())))
  assert_true(
    rejected(() => {
      opt.step_tensors([p.value(), q.value()], scaled=true, max_norm=-1)
    }),
  )
  assert_eq(opt.loss_scale(), Some(32.0))
  for _ in 0..<2 {
    let a = @tensail.scalar(96)
    let b = @tensail.scalar(128)
    let update = opt.step_tensors([a, b], scaled=true).unwrap()
    assert_eq(update.grad_norm, 5.0)
  }
  assert_eq(opt.loss_scale(), Some(64.0))
  assert_eq(opt.step_count(), 3)
}

///|
test "compact gradients and checkpoints reject invalid states transactionally" {
  let p = @nn.Parameter(@tensail.scalar(3))
  let q = @nn.Parameter(@tensail.scalar(4, dtype=F16))
  let opt = @optim.sgd([p, q], lr=2, momentum=0.5)
  assert_true(rejected(() => opt.enable_loss_scaling(initial=0)))
  assert_true(rejected(() => opt.enable_loss_scaling(growth_interval=0)))
  let a = @tensail.scalar(1)
  assert_true(rejected(() => opt.step_tensors([a, a], scaled=true)))
  assert_true(rejected(() => opt.step_tensors([a])))
  assert_true(rejected(() => opt.step_tensors([a, a.reshape([1])])))
  assert_true(rejected(() => opt.step_tensors([a, a.cast(BF16)])))
  assert_true(rejected(() => opt.step_tensors([a, a.scale(50000)])))
  assert_eq(opt.step_count(), 0)
  assert_eq(p.value().item(), 3)
  opt.enable_loss_scaling(initial=16, growth_interval=8)
  ignore(opt.step_tensors([a, a]))
  let file = opt.checkpoint()
  let old = @safetensors.decode(file)
  let tensors = old.tensors
  let metadata = old.metadata
  p.assign(@tensail.scalar(9))
  metadata["growth_tracker"] = "8"
  let invalid = @safetensors.encode(tensors, metadata~)
  assert_true(rejected(() => @optim.restore([p, q], invalid)))
  metadata["growth_tracker"] = "0"
  tensors["master.1"] = a
  let bad = @safetensors.encode(tensors, metadata~)
  assert_true(rejected(() => @optim.restore([p, q], bad)))
  assert_eq(p.value().item(), 9)
  assert_eq(q.value().item(), 2)
}
