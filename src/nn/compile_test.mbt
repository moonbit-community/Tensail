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
  let x = @tensail.ones([4])
  let train = @nn.compile(m, [Fixed(4)], mode=Train)
  let failed = try {
    ignore(train.forward(x))
    false
  } catch {
    @tensail.CaptureError(_) => true
    _ => false
  }
  assert_true(failed)
  assert_eq(train.stats().entries, 0)
  assert_eq(@nn.compile(m, [Fixed(4)]).forward(x).to_array(), x.to_array())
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
    assert_eq(after.steps - before.steps, 6L)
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
