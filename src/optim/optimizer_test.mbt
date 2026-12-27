///|
fn close(
  x : @tensail.Tensor,
  values : Array[Double],
  tol~ : Double = 1.0e-11,
) -> Unit raise {
  assert_eq(x.numel(), values.length())
  for i, actual in x.to_array() {
    assert_true(
      (values[i] - actual).abs() < tol,
      msg="at \{i} got \{actual}, expected \{values[i]}",
    )
  }
}

///|
fn[T] rejected(f : () -> T raise @tensail.TensorError) -> Bool {
  try {
    ignore(f())
    false
  } catch {
    _ => true
  }
}

///|
/// PyTorch 2.16 CPU, float64. F.linear, F.cross_entropy(label_smoothing=0.1),
/// clip_grad_norm_(0.25) and AdamW(lr=0.01, weight_decay=0.1).
test "clipped AdamW and linear gradients agree with two PyTorch steps" {
  let x = @tensail.tensor(
    [-1, 0.5, 1.5, 2, 0.25, -2],
    [3, 2],
    dtype=F64,
    requires_grad=true,
  )
  let w = @nn.Parameter(
    @tensail.tensor([0.5, -0.2, 0.1, 0.3, -0.4, 0.8], [3, 2], dtype=F64),
  )
  let b = @nn.Parameter(@tensail.tensor([0.2, -0.1, 0], [3], dtype=F64))
  let targets = @tensail.indices([0, 2, 1], [3])
  let opt = @optim.adamw([w, b], lr=0.01, weight_decay=0.1)
  let before = w.value()
  let loss = @nn.cross_entropy(
    x.linear(w.value(), bias=b.value()),
    targets,
    label_smoothing=0.1,
  )
  close(loss, [1.4166483135996695])
  let grads = loss.backward()
  close(grads.get(x), [
    -0.19207341348832851, 0.21737649847659055, 0.11625263284814343, -0.12421556193092267,
    0.08993531408749195, -0.11379158777607189,
  ])
  close(grads.get(w.value()), [
    0.43211547034575887, -0.4443823170573236, 0.00006453594246728922, 0.7130840322574601,
    -0.4321800062882261, -0.26870171520013625,
  ])
  close(grads.get(b.value()), [
    0.06516117783097158, -0.08906105320113514, 0.023899875370163567,
  ])
  let stats = opt.step(grads, max_norm=0.25)
  assert_true((stats.grad_norm - 1.07908178029931).abs() < 1.0e-12)
  close(w.value(), [
    0.48950000099888363, -0.1898000009713102, 0.08990668378892704, 0.2897000006053046,
    -0.3896000009987345, 0.809199998393635,
  ])
  close(b.value(), [
    0.18980000662407956, -0.08990000484648326, -0.009999981939975588,
  ])
  // Old gradients cannot be applied twice, but the original graph is still valid.
  assert_true(rejected(() => opt.step(grads)))
  assert_eq(opt.step_count(), 1)
  close(loss.backward().get(before), grads.get(before).to_array())
  let second = @nn.cross_entropy(
    x.linear(w.value(), bias=b.value()),
    targets,
    label_smoothing=0.1,
  )
  close(second, [1.3916637126868872])
  let stats2 = opt.step(second.backward(), max_norm=0.25)
  assert_eq(stats2.step, 2)
  assert_true((stats2.grad_norm - 1.0644490381635279).abs() < 1.0e-12)
  close(w.value(), [
    0.4790083901067465, -0.17960964021719067, 0.09716793211333977, 0.2794106984349621,
    -0.3792111558286059, 0.8183887305222087,
  ])
  close(b.value(), [
    0.17962061915649466, -0.07981279285512013, -0.020000386731732912,
  ])
}

///|
test "missing and nonfinite gradients cannot partially update a group" {
  let a = @nn.Parameter(@tensail.scalar(2))
  let b = @nn.Parameter(@tensail.scalar(0))
  let opt = @optim.adam([a, b])
  assert_true(rejected(() => @optim.sgd([a, a], lr=0.1)))
  assert_true(rejected(() => opt.step(a.value().backward())))
  let bad = a.value().add(b.value().sqrt()).backward()
  assert_true(rejected(() => opt.step(bad)))
  assert_eq(opt.step_count(), 0)
  assert_eq(a.value().item(), 2)
  assert_eq(b.value().item(), 0)
  let valid = a.value().add(b.value()).backward()
  ignore(opt.step(valid))
  close(a.value(), [1.999], tol=1.0e-6)
  close(b.value(), [-0.001], tol=1.0e-6)
}

///|
test "sgd momentum and Nesterov, learning rate changes preserve velocity" {
  let x = @nn.Parameter(@tensail.scalar(2, dtype=F64))
  let opt = @optim.sgd([x], lr=0.1, momentum=0.5, nesterov=true)
  ignore(opt.step(x.value().square().backward()))
  close(x.value(), [1.4])
  opt.set_learning_rate(0.05)
  assert_eq(opt.learning_rate(), 0.05)
  ignore(opt.step(x.value().square().backward()))
  close(x.value(), [1.14])
}

///|
test "SafeTensors restart preserves all optimizer rules, rates and moments" {
  let a = @nn.Parameter(@tensail.tensor([1.0, -2.0], [2], dtype=F64))
  for
    opt in [
      @optim.sgd([a], lr=0.1),
      @optim.sgd([a], lr=0.05, momentum=0.8, nesterov=true, weight_decay=0.03),
      @optim.adam([a], lr=0.01, beta1=0.7, beta2=0.9, weight_decay=0.005),
      @optim.adamw([a], lr=0.01, eps=1.0e-6, weight_decay=0.1),
    ] {
    ignore(opt.step(a.value().square().sum().backward()))
    opt.set_learning_rate(0.003)
    let data = opt.checkpoint()
    let b = @nn.Parameter(@tensail.zeros([2], dtype=F64))
    let restored = @optim.restore([b], data)
    assert_eq(restored.step_count(), 1)
    assert_eq(restored.learning_rate(), opt.learning_rate())
    assert_eq(b.value().to_array(), a.value().to_array())
    for _ in 0..<3 {
      ignore(opt.step(a.value().shift(-0.3).square().sum().backward()))
      ignore(restored.step(b.value().shift(-0.3).square().sum().backward()))
      assert_eq(a.value().to_array(), b.value().to_array())
    }
  }
}

///|
test "a damaged checkpoint does not replace previously loaded parameters" {
  let p = @nn.Parameter(@tensail.scalar(3))
  let q = @nn.Parameter(@tensail.scalar(4))
  let prior = p.value().add(q.value()).backward()
  let data = @optim.adam([p, q]).checkpoint()
  let archive = @safetensors.decode(data)
  archive.tensors["param.0"] = @tensail.scalar(5)
  archive.tensors["second.1"] = @tensail.scalar(-1)
  let damaged = @safetensors.encode(archive.tensors, metadata=archive.metadata)
  assert_true(rejected(() => @optim.restore([p, q], damaged)))
  assert_true(rejected(() => @optim.restore([p], data)))
  assert_true(rejected(() => @optim.restore([q, p], data[:16])))
  assert_eq(p.value().item(), 3)
  assert_eq(prior.get(p.value()).item(), 1)
  assert_eq(prior.get(q.value()).item(), 1)
}

///|
/// Float32 reference for three PyTorch Adam steps with coupled L2 decay.
test "Adam supports offset parameters and non-contiguous gradients" {
  let p = @nn.Parameter(@tensail.arange(9).narrow(0, 1, 6).reshape([2, 3]))
  let opt = @optim.adam(
    [p],
    lr=0.03,
    beta1=0.83,
    beta2=0.98,
    eps=1.0e-7,
    weight_decay=0.05,
  )
  let seed = @tensail.tensor([-0.5, 1, 3, 0.2, -1, 4], [3, 2])
  for i in 1..<4 {
    let grad = p.value().backward(seed=seed.scale(i.to_double()).t())
    ignore(opt.step(grad, max_norm=1.3))
  }
  close(
    p.value(),
    [1.08990097, 1.91000807, 3.08992696, 3.91001558, 4.91002321, 5.91000462],
    tol=1.0e-6,
  )
  let slots = @safetensors.decode(opt.checkpoint()).tensors
  close(
    slots["first.0"],
    [-0.03114881, 0.36178493, -0.04160832, 0.19148274, 0.127644, 0.55398929],
    tol=1.0e-7,
  )
  close(
    slots["second.0"],
    [0.00031267, 0.04199410, 0.00055721, 0.01176792, 0.00523125, 0.09845337],
    tol=1.0e-7,
  )
}

///|
test "overflow in the last Adam moment preserves every earlier weight and slot" {
  let a = @nn.Parameter(@tensail.scalar(1))
  let b = @nn.Parameter(@tensail.scalar(2))
  let opt = @optim.adam([a, b])
  let good = a.value().add(b.value()).backward()
  let bad = a.value().add(b.value().scale(1.0e30)).backward()
  let before = opt.checkpoint()
  assert_true(rejected(() => opt.step(bad)))
  assert_eq(opt.checkpoint(), before)
  ignore(opt.step(good))
  assert_eq(opt.step_count(), 1)
}
