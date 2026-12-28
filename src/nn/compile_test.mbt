///|
test "compiled train and eval rebind tied parameters without retracing" {
  let layer = @nn.Linear(3, 3, rng=@tensail.generator(1024UL))
  let model = @nn.Sequential([layer, @nn.SiLU, layer, @nn.LayerNorm([3])])
  let train = @nn.compile(model, [Symbol("batch"), Fixed(3)], mode=Train)
  let eval = @nn.compile(model, [Symbol("batch"), Fixed(3)])
  let input = @tensail.arange(12).reshape([4, 3]).track()
  assert_eq(train.prepare(input).input_shapes().length(), 5)
  for i in 0..<3 {
    if i > 0 {
      layer.weight.assign(layer.weight.value().shift(0.2))
    }
    let reference = model.forward(input, Train)
    let y = train.forward(input)
    check_values(y, reference.to_array())
    let grads = y.square().mean().backward()
    let want = reference.square().mean().backward()
    for p in model.parameters() {
      check_values(grads.get(p.value()), want.get(p.value()).to_array())
    }
    let z = eval.forward(input)
    check_values(z, y.to_array())
    let frozen = z.sum().backward()
    assert_true(frozen.find(input) is Some(_))
    assert_true(frozen.find(layer.weight.value()) is None)
  }
  assert_eq(train.stats().misses, 1L)
  assert_eq(eval.stats().misses, 1L)
  eval.clear_cache()
  assert_eq(eval.stats().entries, 0)
}

///|
test "automatic capture of multi-head attention covers different batch and sequence lengths" {
  for causal in [false, true] {
    let m = @nn.SelfAttention(8, 2, causal~, rng=@tensail.generator(1023UL))
    let program = @nn.compile(
      m,
      [Symbol("B"), Bounded("T", 1, 64), Fixed(8)],
      mode=Train,
    )
    for shape in [[2, 5, 8], [1, 3, 8], [2, 5, 8]] {
      let x = @tensail.randn(shape, rng=@tensail.generator(4321UL)).track()
      let want = m.forward(x, Train)
      check_values(program.forward(x), want.to_array())
      let joint = program.prepare(x).with_gradients([0, 1, 2, 3, 4], seed=true)
      let seed = @tensail.ones(shape)
      let grads = want.backward(seed~)
      let params = m.parameters().map(p => p.value())
      let inputs = [x, ..params, seed]
      let ys = joint.run(inputs)
      for i, leaf in [x, ..params] {
        check_values(ys[i + 1], grads.get(leaf).to_array())
      }
      if @tensail.metal_metrics() is Some(_) {
        let gpu = joint.metal().run(inputs.map(t => t.detach().to_metal()))
        for i, result in gpu {
          let expected = ys[i].to_array()
          for j, v in result.download().to_array() {
            assert_true(
              (v - expected[j]).abs() < 2.0e-5 * (1.0 + expected[j].abs()),
            )
          }
        }
      }
    }
    assert_eq(program.stats().misses, 2L)
  }
}

///|
test "device parameter uploads follow leaf replacement, independently of plan eviction" {
  guard @tensail.metal_metrics() is Some(_) else { return }
  let layer = @nn.Linear(3, 2, rng=@tensail.generator(8675309UL))
  let model = @nn.compile(layer, [Symbol("B"), Fixed(3)], capacity=1)
  let sample = @tensail.ones([1, 3])
  let x = sample.to_metal()
  ignore(model.prepare(sample))
  let before = @tensail.metal_metrics().unwrap()
  let old = model.forward_metal(x)
  let again = model.forward_metal(x)
  assert_eq(
    @tensail.metal_metrics().unwrap().uploaded_bytes - before.uploaded_bytes,
    32L,
  )
  let bias = layer.bias.unwrap()
  bias.assign(bias.value().shift(2.0))
  let changed = model.forward_metal(x)
  assert_eq(
    @tensail.metal_metrics().unwrap().uploaded_bytes - before.uploaded_bytes,
    40L,
  )
  check_values(changed.download(), layer.forward(sample, Eval).to_array())
  check_values(old.download(), changed.download().shift(-2).to_array())
  assert_eq(old.download().to_array(), again.download().to_array())
  let other = @tensail.ones([2, 3])
  ignore(model.prepare(other))
  let a = other.to_metal()
  let bytes = @tensail.metal_metrics().unwrap().uploaded_bytes
  ignore(model.forward_metal(a))
  assert_eq(@tensail.metal_metrics().unwrap().uploaded_bytes, bytes)
}

///|
test "training dropout cannot freeze a random mask" {
  let m = @nn.Dropout(0.5)
  let x = @tensail.ones([64])
  let train = @nn.compile(m, [Fixed(64)], mode=Train)
  let failed = try {
    ignore(train.forward(x))
    false
  } catch {
    @tensail.InvalidArgument(_) => true
    _ => false
  }
  assert_true(failed)
  let key = @tensail.RandomKey(13UL)
  let a = train.forward(x, key~)
  assert_eq(a.to_array(), train.forward(x, key~).to_array())
  assert_true(a.to_array() != train.forward(x, key=key.advance()).to_array())
  assert_eq(train.stats().entries, 1)
  assert_eq(@nn.compile(m, [Fixed(64)]).forward(x).to_array(), x.to_array())
}

///|
test "autocast keeps reusable weight leaves compact and affine bias wide on device" {
  guard @tensail.metal_compact_available() else { return }
  let layer = @nn.Linear(5, 3, rng=@tensail.generator(101UL))
  let x = @tensail.ones([4, 5])
  let input = x.to_metal()
  for autocast in [@tensail.F16, BF16] {
    let model = @nn.compile(layer, [Symbol("N"), Fixed(5)], autocast~)
    let expected = model.forward(x)
    let before = @tensail.metal_metrics().unwrap()
    check_values(model.forward_metal(input).download(), expected.to_array())
    check_values(model.forward_metal(input).download(), expected.to_array())
    let after = @tensail.metal_metrics().unwrap()
    assert_eq(after.uploaded_bytes - before.uploaded_bytes, 42L)
    // Each call packs the data and runs a product with its bias epilogue.
    assert_eq(after.steps - before.steps, 4L)
    layer.weight.assign(layer.weight.value().shift(0.2))
    check_values(
      model.forward_metal(input).download(),
      model.forward(x).to_array(),
    )
    assert_eq(
      @tensail.metal_metrics().unwrap().uploaded_bytes - after.uploaded_bytes,
      30L,
    )
  }
}

///|
test "compiled regression and binary objectives retain gradients at zero, edges and tails" {
  let x = @tensail.tensor(
    [-30, -1, -0.1, 0, 0.1, 1, 30],
    [7],
    requires_grad=true,
  )
  let y = @tensail.tensor([0, 1, 0, 0, 1, 0, 1], [7])
  fn objectives(
    x : @tensail.Tensor,
    y : @tensail.Tensor,
  ) -> Array[@tensail.Tensor] raise @tensail.TensorError {
    [
      @nn.binary_cross_entropy_with_logits(x, y, reduction=Unreduced),
      @nn.l1_loss(x, y, reduction=Unreduced),
      @nn.huber_loss(x, y, reduction=Unreduced),
      x.clamp(-0.1, 0.1),
      x.log_sigmoid(),
    ]
  }
  let reference = objectives(x, y)
  let plan = @tensail.capture([x, y], xs => objectives(xs[0], xs[1]))
  for i, output in reference {
    let joint = plan.with_gradients([0], output=i, seed=true)
    let seed = @tensail.ones([7])
    let inputs = [x.detach(), y, seed]
    let expected = output.backward(seed~).get(x)
    for use_metal in [false, true] {
      if use_metal && @tensail.metal_metrics() is None {
        continue
      }
      let values = if use_metal {
        joint.metal().run(inputs.map(t => t.to_metal())).map(t => t.download())
      } else {
        joint.run(inputs)
      }
      check_values(values[i], output.to_array())
      check_values(values[reference.length()], expected.to_array())
      if i == 0 {
        for j in [0, 6] {
          assert_true(
            (values[0].to_array()[j] / output.to_array()[j] - 1).abs() < 2.0e-6,
          )
        }
      }
    }
  }
}

///|
test "probability cross entropy agrees with indexed labels and accepts soft targets" {
  let x = @tensail.tensor([2, -1, 0, -4, 5, 2], [2, 3], requires_grad=true)
  let labels = @tensail.indices([0, 2], [2])
  let probs = labels.one_hot(3)
  let a = @nn.cross_entropy(x, labels)
  let b = @nn.cross_entropy_probs(x, probs)
  check_values(b, a.to_array())
  check_values(b.backward().get(x), a.backward().get(x).to_array())
  let soft = probs.scale(0.7).shift(0.1)
  let target = @nn.cross_entropy(x, labels, label_smoothing=0.3)
  let plan = @tensail.capture([x, probs], xs => {
    [@nn.cross_entropy_probs(xs[0], xs[1])]
  }).with_gradients([0])
  let result = plan.run([x, soft])
  check_values(result[0], target.to_array())
  check_values(result[1], target.backward().get(x).to_array())
  if @tensail.metal_metrics() is Some(_) {
    let gpu = plan.metal().run([x.detach().to_metal(), soft.to_metal()])
    check_values(gpu[0].download(), result[0].to_array())
    check_values(gpu[1].download(), result[1].to_array())
  }
}
