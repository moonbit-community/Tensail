///|
test "Metal training stays resident from objective to optimizer and publishes on sync" {
  guard @tensail.metal_metrics() is Some(_) else { return }
  let w = @nn.Parameter(@tensail.zeros([1, 1]))
  let opt = @optim.sgd([w], lr=0.25)
  let trainer = opt.metal([[Symbol("batch"), Fixed(1)]], xs => {
    xs[0].matmul(w.value()).shift(-2.0).square().mean()
  })
  let a = [@tensail.ones([3, 1]).to_metal()]
  let b = [@tensail.ones([7, 1]).to_metal()]
  let saved = trainer.parameters()[0]
  let before = @tensail.metal_metrics().unwrap()
  let result = trainer.run([a, b, a, b, a])
  let after = @tensail.metal_metrics().unwrap()
  assert_eq(after.submissions - before.submissions, 5L)
  assert_eq(after.completed - before.completed, 5L)
  assert_eq(after.uploaded_bytes, before.uploaded_bytes)
  assert_eq(after.downloaded_bytes - before.downloaded_bytes, 32L)
  assert_eq(trainer.stats().misses, 2L)
  assert_eq(trainer.stats().hits, 3L)
  assert_eq(trainer.step_count(), 5)
  assert_eq(opt.step_count(), 0)
  assert_true((result.loss - 0.015625).abs() < 1.0e-6)
  assert_true((result.update.unwrap().grad_norm - 0.25).abs() < 1.0e-6)
  assert_eq(w.value().item(), 0.0)
  close(trainer.parameters()[0].download(), [1.9375], tol=1.0e-6)
  close(saved.download(), [0.0])
  trainer.sync()
  close(w.value(), [1.9375], tol=1.0e-6)
  assert_eq(opt.step_count(), 5)
  assert_eq(trainer.step(a).update.unwrap().step, 6)
  trainer.sync()
  close(w.value(), [1.96875], tol=1.0e-6)
}

///|
test "Metal SGD, momentum, Nesterov, Adam and AdamW match host updates and checkpoints" {
  guard @tensail.metal_metrics() is Some(_) else { return }
  for kind in 0..<5 {
    fn optimizer(
      params : Array[@nn.Parameter],
    ) -> @optim.Optimizer raise @tensail.TensorError {
      let lr = 0.05
      let weight_decay = 0.07
      match kind {
        0 => @optim.sgd(params, lr~, weight_decay~)
        1 | 2 =>
          @optim.sgd(
            params,
            lr~,
            weight_decay~,
            momentum=0.9,
            nesterov=kind == 2,
          )
        3 =>
          @optim.adam(
            params,
            lr~,
            weight_decay~,
            beta1=0.7,
            beta2=0.99999,
            eps=1.0e-5,
          )
        _ => @optim.adamw(params, lr~, weight_decay~)
      }
    }
    let layer = @nn.Linear(13, 5, rng=@tensail.generator(17UL))
    let other = @nn.Linear(13, 5, rng=@tensail.generator(17UL))
    let cpu = optimizer(layer.parameters())
    let opt = optimizer(other.parameters())
    let x = @tensail.randn([4, 13], rng=@tensail.generator(73UL))
    let y = @tensail.randn([4, 5], rng=@tensail.generator(190UL))
    let device = [x.to_metal(), y.to_metal()]
    let trainer = opt.metal(
      [[Symbol("n"), Fixed(13)], [Symbol("n"), Fixed(5)]],
      xs => @nn.mse_loss(other.forward(xs[0], Train), xs[1]),
      max_norm=0.17,
    )
    for i in 0..<9 {
      if i == 4 {
        cpu.set_learning_rate(0.017)
        opt.set_learning_rate(0.017)
      }
      let loss = @nn.mse_loss(layer.forward(x, Train), y)
      let expected = cpu.step(loss.backward(), max_norm=0.17)
      let got = trainer.step(device) catch {
        @tensail.DeviceError(msg) => fail("rule \{kind}: \{msg}")
        e => raise e
      }
      let info = got.update.unwrap()
      assert_eq(info.step, expected.step)
      assert_true((info.grad_norm - expected.grad_norm).abs() < 2.0e-5)
      assert_true((info.clip_scale - expected.clip_scale).abs() < 2.0e-5)
      assert_true((got.loss - loss.item()).abs() < 2.0e-5)
    }
    trainer.sync()
    let reference = @safetensors.decode(cpu.checkpoint())
    let actual = @safetensors.decode(opt.checkpoint())
    assert_eq(reference.metadata, actual.metadata)
    for name, value in reference.tensors {
      close(actual.tensors[name], value.to_array(), tol=3.0e-6)
    }
    let before = @tensail.metal_metrics().unwrap()
    trainer.sync()
    assert_eq(
      before.downloaded_bytes,
      @tensail.metal_metrics().unwrap().downloaded_bytes,
    )
    let resumed = @optim.restore(other.parameters(), opt.checkpoint())
    let next = @nn.mse_loss(other.forward(x, Train), y)
    ignore(resumed.step(next.backward(), max_norm=0.17))
    ignore(
      cpu.step(
        @nn.mse_loss(layer.forward(x, Train), y).backward(),
        max_norm=0.17,
      ),
    )
    close(other.weight.value(), layer.weight.value().to_array(), tol=3.0e-6)
    assert_true(rejected(() => trainer.step(device)))
    assert_true(rejected(() => trainer.sync()))
  }
}

///|
test "scaled Metal runs skip whole groups, carry scale across batches and resume on device" {
  guard @tensail.metal_metrics() is Some(_) else { return }
  let net = @nn.Linear(1, 1, rng=@tensail.generator(9UL))
  let params = net.parameters()
  for p in params {
    p.assign(@tensail.zeros(p.value().shape()))
  }
  fn session(
    opt : @optim.Optimizer,
  ) -> @optim.MetalTrainer raise @tensail.TensorError {
    opt.metal(
      [[Fixed(1), Fixed(1)]],
      xs => net.forward(xs[0], Train).shift(-2).square().mean(),
      autocast=F16,
    )
  }
  let opt = @optim.adamw(params, lr=0.05)
  opt.enable_loss_scaling(initial=32768, growth_interval=2)
  let device = session(opt)
  let a = [@tensail.ones([1, 1]).to_metal()]
  let skipped = device.step(a) catch {
    @tensail.DeviceError(msg) => fail(msg)
    e => raise e
  }
  assert_true(skipped.update is None)
  assert_eq(device.step_count(), 0)
  assert_eq(device.loss_scale(), Some(16384.0))
  device.sync()
  assert_eq(opt.loss_scale(), Some(16384.0))
  for p in params {
    assert_eq(p.value().item(), 0.0)
  }
  // Gradient 4 * 16384 is still outside F16. At 8192 it fits.
  let result = device.run([a, a])
  assert_eq(result.update.unwrap().step, 1)
  assert_eq(device.loss_scale(), Some(8192.0))
  for w in device.parameters() {
    close(w.download(), [0.05], tol=1.0e-6)
  }
  device.sync()
  let checkpoint = opt.checkpoint()
  let expected = device.step(a)
  let snapshot = device.parameters()
  let restored = @optim.restore(params, checkpoint)
  let continued = session(restored)
  let actual = continued.step(a)
  assert_eq(actual.loss, expected.loss)
  assert_eq(continued.loss_scale(), Some(16384.0))
  assert_eq(continued.step_count(), 2)
  for i, w in continued.parameters() {
    close(w.download(), snapshot[i].download().to_array())
  }
}

///|
test "device rejects invalid contracts and host state changes without fallback" {
  let p = @nn.Parameter(@tensail.ones([1]))
  let opt = @optim.sgd([p], lr=0.1)
  let spec = [[@tensail.Bounded("b", 1, 4)], [@tensail.Symbol("b")]]
  fn loss(
    xs : Array[@tensail.Tensor],
  ) -> @tensail.Tensor raise @tensail.TensorError {
    p.value().mul(xs[0]).sub(xs[1]).sum()
  }
  assert_true(rejected(() => opt.metal(spec, loss, max_norm=-1)))
  assert_true(rejected(() => opt.metal(spec, loss, max_norm=1.0e-39)))
  assert_true(rejected(() => opt.metal(spec, loss, autocast=F32)))
  assert_true(rejected(() => opt.metal(spec, loss, capacity=0)))
  for dtype in [@tensail.F64, BF16, F16] {
    let other = @optim.sgd([@nn.Parameter(@tensail.ones([1], dtype~))], lr=0.1)
    assert_true(rejected(() => other.metal(spec, loss)))
  }
  guard @tensail.metal_metrics() is Some(_) else {
    let result = Ok(opt.metal(spec, loss)) catch { e => Err(e) }
    guard result is Err(@tensail.DeviceError(_)) else {
      fail("expected an unavailable Metal backend")
    }
    return
  }
  let trainer = opt.metal(spec, loss, capacity=1)
  let a = @tensail.ones([2]).to_metal()
  let b = @tensail.ones([3]).to_metal()
  let large = @tensail.ones([5]).to_metal()
  assert_true(rejected(() => trainer.run([])))
  assert_true(rejected(() => trainer.step([a])))
  assert_true(rejected(() => trainer.step([a, b])))
  assert_true(rejected(() => trainer.step([large, large])))
  if @tensail.metal_compact_available() {
    let half = @tensail.ones([2], dtype=F16).to_metal()
    assert_true(rejected(() => trainer.step([a, half])))
  }
  let missing = opt.metal(spec, xs => xs[0].sum())
  assert_true(rejected(() => missing.step([a, a])))
  let vector = opt.metal(spec, xs => xs[0].mul(p.value()))
  assert_true(rejected(() => vector.step([a, a])))
  assert_eq(trainer.step_count(), 0)
  ignore(trainer.run([[a, a], [b, b], [a, a]]))
  assert_eq(trainer.stats().evictions, 2L)
  assert_eq(trainer.stats().entries, 1)
  p.assign(@tensail.zeros([1]))
  assert_true(rejected(() => trainer.sync()))
  assert_true(rejected(() => trainer.step([a, a])))
  assert_eq(p.value().item(), 0)
  assert_eq(opt.step_count(), 0)
  let other = opt.metal(spec, loss)
  opt.enable_loss_scaling()
  assert_true(rejected(() => other.step([a, a])))
  opt.enable_loss_scaling(initial=1.0e-39)
  assert_true(rejected(() => opt.metal(spec, loss)))
}

///|
test "GPU clipping is stable across chunks, small gradients, empty slots and large finite squares" {
  guard @tensail.metal_metrics() is Some(_) else { return }
  let p = @nn.Parameter(@tensail.zeros([4097]))
  let q = @nn.Parameter(@tensail.zeros([0, 4]))
  let opt = @optim.sgd([p, q], lr=1)
  let trainer = opt.metal(
    [[Fixed(4097)]],
    xs => p.value().mul(xs[0]).sum().add(q.value().sum()),
    max_norm=2,
  )
  let data = Array::make(4097, 1.0e-24)
  data[1] = 3.0e25
  data[4096] = -4.0e25
  let input = @tensail.tensor(data, [4097]).to_metal()
  let update = trainer.step([input]).update.unwrap()
  assert_true((update.grad_norm / 5.0e25 - 1).abs() < 1.0e-6)
  assert_true((update.clip_scale / 4.0e-26 - 1).abs() < 1.0e-6)
  trainer.sync()
  let w = p.value().to_array()
  assert_true((w[1] + 1.2).abs() < 1.0e-6)
  assert_true((w[4096] - 1.6).abs() < 1.0e-6)
  assert_eq(q.value().shape(), [0, 4])
  let tiny = @tensail.full([4097], 1.0e-25).to_metal()
  let tiny_norm = trainer.step([tiny]).update.unwrap().grad_norm
  assert_true((tiny_norm / (4097.0.sqrt() * 1.0e-25) - 1).abs() < 1.0e-6)
}

///|
test "clipping preserves finite updates even when the multiplier underflows Float32" {
  guard @tensail.metal_metrics() is Some(_) else { return }
  // The norm can be either inside or outside Float32. In both cases
  // multiplying by a rounded-to-zero clip coefficient would lose the step.
  for magnitude in [5.0e37, 2.0e38] {
    let p = @nn.Parameter(@tensail.zeros([4]))
    let opt = @optim.sgd([p], lr=1)
    let trainer = opt.metal(
      [[Fixed(4)]],
      xs => p.value().mul(xs[0]).sum(),
      max_norm=1,
    )
    let x = @tensail.full([4], magnitude).to_metal()
    let stats = trainer.step([x]).update.unwrap()
    assert_true((stats.grad_norm / (2 * magnitude) - 1).abs() < 1.0e-6)
    assert_true((stats.clip_scale * stats.grad_norm - 1).abs() < 1.0e-6)
    close(trainer.parameters()[0].download(), Array::make(4, -0.5), tol=1.0e-6)
  }
}

///|
test "grouped AdamW preserves optimizer order across partial tiles and empty parameters" {
  guard @tensail.metal_metrics() is Some(_) else { return }
  let sizes = [257, 1, 1025, 31, 0, 32, 3, 513, 9]
  let params = sizes.map(n => @nn.Parameter(@tensail.ones([n])))
  let cpu = @optim.adamw(params, lr=0.02)
  cpu.enable_loss_scaling(initial=64, growth_interval=3)
  fn loss(
    ps : Array[@nn.Parameter],
    x : @tensail.Tensor,
  ) -> @tensail.Tensor raise @tensail.TensorError {
    let mut y = @tensail.scalar(0)
    for i, p in ps {
      y = y.add(p.value().square().sum().scale((i + 1).to_double()))
    }
    y.mul(x.mean())
  }
  // Start the session with nonzero moments and a partially filled scaler.
  ignore(cpu.backward_step(loss(params, @tensail.scalar(1)), max_norm=1))
  let other = sizes.map(n => @nn.Parameter(@tensail.zeros([n])))
  let opt = @optim.restore(other, cpu.checkpoint())
  let trainer = opt.metal([[Symbol("n")]], xs => loss(other, xs[0]), max_norm=1)
  let batches = []
  for n in [3, 7, 33, 7, 3, 33, 7] {
    let x = @tensail.full([n], if n == 7 { -2.0 } else { 0.5 })
    ignore(cpu.backward_step(loss(params, x), max_norm=1))
    batches.push([x.to_metal()])
  }
  ignore(trainer.run(batches))
  trainer.sync()
  let expected = @safetensors.decode(cpu.checkpoint())
  let actual = @safetensors.decode(opt.checkpoint())
  assert_eq(actual.metadata, expected.metadata)
  for name, value in expected.tensors {
    close(actual.tensors[name], value.to_array(), tol=3.0e-6)
  }
}

///|
test "nonfinite candidates, invalid data and late shape errors roll back a whole Metal run" {
  guard @tensail.metal_metrics() is Some(_) else { return }
  let p = @nn.Parameter(@tensail.scalar(0))
  let q = @nn.Parameter(@tensail.scalar(0))
  let opt = @optim.adam([p, q], lr=0.01)
  let trainer = opt.metal([[]], xs => q.value().mul(xs[0]).add(p.value()))
  let good = [@tensail.scalar(1).to_metal()]
  let bad_shape = [@tensail.ones([1]).to_metal()]
  let huge = [@tensail.scalar(1.0e30).to_metal()]
  let nan = [@tensail.scalar(0.0 / 0.0).to_metal()]
  ignore(trainer.step(good))
  trainer.sync()
  let before = opt.checkpoint()
  // With a finite objective and a finite gradient the second moment can
  // still overflow. The first parameter must not be advanced either.
  for invalid in [huge, nan, bad_shape] {
    let start = @tensail.metal_metrics().unwrap()
    assert_true(
      rejected(() => trainer.run([good, good, invalid, good, good, good])),
    )
    let end = @tensail.metal_metrics().unwrap()
    assert_eq(
      end.completed - start.completed,
      end.submissions - start.submissions,
    )
    assert_eq(trainer.step_count(), 1)
    trainer.sync()
    assert_eq(opt.checkpoint(), before)
    for w in trainer.parameters() {
      close(w.download(), [-0.01], tol=1.0e-6)
    }
  }
  ignore(trainer.step(good))
  trainer.sync()
  close(p.value(), [-0.02], tol=1.0e-6)
  close(q.value(), [-0.02], tol=1.0e-6)
}

///|
test "large step counters survive Metal, including rollback at the signed limit" {
  guard @tensail.metal_metrics() is Some(_) else { return }
  let p = @nn.Parameter(@tensail.scalar(1.0))
  let opt = @optim.adamw([p], lr=0.1, beta1=0.0, beta2=0.0, weight_decay=0)
  let archive = @safetensors.decode(opt.checkpoint())
  archive.metadata["step"] = "2147483646"
  let host = @optim.restore(
    [p],
    @safetensors.encode(archive.tensors, metadata=archive.metadata),
  )
  let trainer = host.metal([], _ => p.value())
  assert_true(rejected(() => trainer.run([[], []])))
  assert_eq(trainer.step_count(), 2147483646)
  assert_eq(trainer.step([]).update.unwrap().step, 2147483647)
  assert_true(rejected(() => trainer.step([])))
  trainer.sync()
  assert_eq(host.step_count(), 2147483647)
  close(p.value(), [0.9], tol=1.0e-6)
}

///|
test "causal attention, normalization and tied weights train in mixed precision" {
  guard @tensail.metal_metrics() is Some(_) else { return }
  let rng = @tensail.generator(510UL)
  let tied = @nn.Linear(64, 64, rng~)
  let model = @nn.Sequential([
    tied,
    @nn.SiLU,
    @nn.SelfAttention(64, 2, causal=true, rng~),
    @nn.LayerNorm([64]),
    tied,
  ])
  let params = model.parameters()
  let opt = @optim.adamw(params, lr=0.004)
  let trainer = opt.metal(
    [
      [Symbol("b"), Symbol("t"), Fixed(64)],
      [Symbol("b"), Symbol("t"), Fixed(64)],
    ],
    xs => @nn.mse_loss(model.forward(xs[0], Train), xs[1]),
    autocast=BF16,
    max_norm=1.0,
  )
  let x = @tensail.randn([2, 7, 64], rng~)
  let target = x.tanh()
  let batch = [x.to_metal(), target.to_metal()]
  let initial = trainer.step(batch).loss
  let last = trainer.run(Array::make(16, batch))
  assert_true(
    last.loss < initial * 0.3,
    msg="loss went from \{initial} to \{last.loss}",
  )
  assert_eq(trainer.step_count(), 17)
  let weights = trainer.parameters()
  let short = [
    @tensail.ones([1, 3, 64]).to_metal(),
    @tensail.zeros([1, 3, 64]).to_metal(),
  ]
  trainer.sync()
  for i, p in params {
    close(p.value(), weights[i].download().to_array())
  }
  let after = @nn.mse_loss(model.forward(x, Eval), target)
  assert_true(after.item() < initial * 0.3)
  ignore(trainer.step(short))
  assert_eq(trainer.stats().misses, 2L)
}

///|
/// Compared with 17 updates using PyTorch 2.16 MPS _fused_adamw_ and
/// MLX 0.33 value_and_grad with bias-corrected AdamW and the same clipping.
test "queued classification preserves snapshots and reuses scratch beyond the in-flight window" {
  guard @tensail.metal_metrics() is Some(_) else { return }
  let x = @tensail.tensor([-1, 0.5, 1.5, 2, 0.25, -2], [3, 2]).to_metal()
  let target = @tensail.indices([0, 2, 1], [3]).one_hot(3).to_metal()
  let w = @nn.Parameter(
    @tensail.tensor([0.5, -0.2, 0.1, 0.3, -0.4, 0.8], [3, 2]),
  )
  let b = @nn.Parameter(@tensail.tensor([0.2, -0.1, 0], [3]))
  let opt = @optim.adamw([w, b], lr=0.01, weight_decay=0.1)
  let trainer = opt.metal(
    [[Fixed(3), Fixed(2)], [Fixed(3), Fixed(3)]],
    xs => {
      @nn.cross_entropy_probs(xs[0].linear(w.value(), bias=b.value()), xs[1])
    },
    max_norm=0.25,
  )
  let batch = [x, target]
  ignore(trainer.step(batch))
  let saved = trainer.parameters()[0]
  let before = @tensail.metal_metrics().unwrap()
  ignore(trainer.run(Array::make(2, batch)))
  let middle = @tensail.metal_metrics().unwrap()
  let result = trainer.run(Array::make(14, batch))
  let after = @tensail.metal_metrics().unwrap()
  fn requests(m : @tensail.MetalMetrics) -> Int64 {
    m.allocations + m.reuses
  }
  assert_true(
    requests(after) - requests(middle) <= requests(middle) - requests(before),
  )
  assert_eq(after.downloaded_bytes - before.downloaded_bytes, 64L)
  assert_eq(after.uploaded_bytes, before.uploaded_bytes)
  assert_true((result.loss - 1.03586936).abs() < 3.0e-6)
  assert_true((result.update.unwrap().grad_norm - 0.96538019).abs() < 3.0e-6)
  trainer.sync()
  close(
    saved.download(),
    [0.48950002, -0.18979999, 0.08990732, 0.28970003, -0.38960001, 0.80919999],
    tol=3.0e-6,
  )
  close(
    w.value(),
    [0.32240495, -0.02817089, 0.24532542, 0.12645192, -0.22428432, 0.95504081],
    tol=3.0e-6,
  )
  close(b.value(), [0.04744523, 0.06262434, -0.17247824], tol=3.0e-6)
}
