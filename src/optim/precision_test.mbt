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
  metadata["philox_seed"] = "42"
  let partial = @safetensors.encode(tensors, metadata~)
  assert_true(rejected(() => @optim.restore([p, q], partial)))
  metadata["philox_counter"] = "18446744073709551616"
  let overflow = @safetensors.encode(tensors, metadata~)
  assert_true(rejected(() => @optim.restore([p, q], overflow)))
  metadata["philox_counter"] = "0"
  tensors["master.1"] = a
  let bad = @safetensors.encode(tensors, metadata~)
  assert_true(rejected(() => @optim.restore([p, q], bad)))
  assert_eq(p.value().item(), 9)
  assert_eq(q.value().item(), 2)
}

///|
test "train a captured mixed graph through overflow, batch changes and a checkpoint" {
  for device in [false, true] {
    if device && @tensail.metal_metrics() is None {
      continue
    }
    let linear = @nn.Linear(1, 1, bias=false, rng=@tensail.generator(23UL))
    linear.weight.assign(@tensail.zeros([1, 1]))
    let params = linear.parameters()
    let mut opt = @optim.sgd(params, lr=0.25)
    opt.enable_loss_scaling(initial=32768, growth_interval=4)
    let graph = @tensail.DynamicPlan::capture(
        [
          [Symbol("batch"), Fixed(1)],
          [Symbol("batch"), Fixed(1)],
          [Fixed(1), Fixed(1)],
        ],
        xs => [@nn.mse_loss(linear.forward(xs[0], Train), xs[1])],
      )
      .with_gradients([2], seed=[])
      .autocast(F16)
    let mut skipped = 0
    for attempt in 0..<18 {
      let batch = if attempt < 4 || attempt % 2 == 0 { 1 } else { 3 }
      let x = @tensail.ones([batch, 1])
      let args = [
        x,
        x.scale(2),
        linear.weight.value(),
        @tensail.scalar(opt.loss_scale().unwrap()),
      ]
      let values = if device {
        ignore(graph.prepare(args))
        let executable = graph.metal(args.map(t => t.shape()), compact=[2])
        let storage = executable.input_dtypes()
        let inputs = Array::makei(args.length(), i => {
          args[i].detach().cast(storage[i]).to_metal()
        })
        executable.run(inputs).map(t => t.download())
      } else {
        graph.run(args)
      }
      if opt.step_tensors(values[1:], scaled=true) is None {
        skipped += 1
        assert_eq(opt.step_count(), 0)
        assert_eq(linear.weight.value().item(), 0.0)
      }
      if attempt == 6 {
        opt = @optim.restore(params, opt.checkpoint())
      }
    }
    assert_eq(skipped, 2)
    assert_eq(opt.step_count(), 16)
    assert_eq(graph.stats().misses, 2L)
    assert_true((linear.weight.value().item() - 2.0).abs() <= 0.001)
  }
}
