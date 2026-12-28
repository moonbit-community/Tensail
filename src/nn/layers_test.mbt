///|
test "sequential handles heterogeneous layers and tied parameters" {
  let rng = @tensail.generator(123UL)
  let layer = @nn.Linear(3, 3, rng~)
  let model = @nn.Sequential([layer, @nn.Tanh, layer, @nn.LayerNorm([3])])
  assert_eq(model.parameters().length(), 4)
  let x = @tensail.rand([4, 3], rng~)
  let train = model.forward(x, Train)
  let inference = model.forward(x, Eval)
  assert_eq(train.to_array(), inference.to_array())
  assert_true(train.requires_grad())
  assert_false(inference.requires_grad())
  let grads = train.square().sum().backward()
  for p in model.parameters() {
    let grad = grads.get(p.value())
    assert_eq(grad.shape(), p.value().shape())
    assert_true(grad.all_finite())
  }
  let tracked = x.track()
  let frozen = model.forward(tracked, Eval).sum().backward()
  assert_true(frozen.find(tracked) is Some(_))
  assert_true(frozen.find(layer.weight.value()) is None)
}

///|
test "dropout reuses the forward mask in backward and eval leaves RNG alone" {
  let d = @nn.Dropout(0.5, rng=@tensail.generator(31UL))
  let other = @nn.Dropout(0.5, rng=@tensail.generator(31UL))
  let x = @tensail.ones([64], requires_grad=true)
  assert_eq(d.forward(x, Eval).to_array(), x.to_array())
  let masked = d.forward(x, Train)
  assert_eq(masked.to_array(), other.forward(x, Train).to_array())
  assert_eq(masked.to_array(), masked.sum().backward().get(x).to_array())
  assert_true(masked.to_array().contains(0))
  assert_true(masked.to_array().contains(2))
  assert_true(d.forward(x, Train).to_array() != masked.to_array())
}

///|
test "embedding and RMSNorm keep repeated tokens connected" {
  let embedding = @nn.Embedding(3, 2, rng=@tensail.generator(18UL))
  let norm = @nn.RMSNorm(2)
  let tokens = @tensail.indices([1, 1], [1, 2])
  let y = embedding.forward(tokens, Train)
  let g = norm.forward(y, Train).sum().backward()
  let dw = g.get(embedding.weight.value())
  assert_eq(dw.select(0, 0).to_array(), [0, 0])
  assert_eq(dw.select(0, 2).to_array(), [0, 0])
  assert_true(dw.select(0, 1).norm_value() > 0)
  assert_true(g.get(norm.weight.value()).all_finite())
}

///|
test "regression and classification losses preserve finite tails" {
  let p = @tensail.tensor([-2, 0, 0.5, 4], [4], requires_grad=true)
  let t = @tensail.zeros([4])
  assert_eq(@nn.mse_loss(p, t).item(), 5.0625)
  assert_eq(@nn.l1_loss(p, t, reduction=Sum).item(), 6.5)
  let huber = @nn.huber_loss(p, t, reduction=Unreduced)
  assert_eq(huber.to_array(), [1.5, 0, 0.125, 3.5])
  assert_eq(huber.sum().backward().get(p).to_array(), [-1, 0, 0.5, 1])
  let logits = @tensail.tensor(
    [-1000, 1000, -1000, 1000, 0],
    [5],
    requires_grad=true,
  )
  let labels = @tensail.tensor([0, 1, 1, 0, 1], [5])
  let bce = @nn.binary_cross_entropy_with_logits(logits, labels, reduction=Sum)
  assert_true(bce.item().is_close(2000.693147, absolute_tolerance=0.0001))
  assert_eq(bce.backward().get(logits).to_array(), [0, 0, -1, 1, -0.5])
  let scores = @tensail.tensor([1000, -1000], [1, 2], requires_grad=true)
  let loss = @nn.cross_entropy(scores, @tensail.indices([1], [1]))
  assert_eq(loss.item(), 2000)
  assert_eq(loss.backward().get(scores).to_array(), [1, -1])
  let masked = @tensail.tensor([0, -1.0 / 0.0], [1, 2], requires_grad=true)
  let uniform = @nn.cross_entropy(
    masked,
    @tensail.indices([1], [1]),
    label_smoothing=1.0,
  )
  assert_true(uniform.item().is_pos_inf())
  assert_eq(uniform.backward().get(masked).to_array(), [0.5, -0.5])
}

///|
test "convolutional feature extractor sends gradients through both pooling layers" {
  let rng = @tensail.generator(57UL)
  let conv = @nn.Conv2d(2, 4, (3, 3), padding=(1, 1), groups=2, rng~)
  let model = @nn.Sequential([
    conv,
    @nn.ReLU,
    @nn.MaxPool2d((2, 2)),
    @nn.AvgPool2d((2, 2)),
    @nn.Flatten,
    @nn.Linear(16, 3, rng~),
  ])
  let x = @tensail.randn([3, 2, 8, 8], rng~, requires_grad=true)
  let logits = model.forward(x, Train)
  assert_eq(logits.shape(), [3, 3])
  assert_eq(logits.to_array(), model.forward(x, Eval).to_array())
  assert_eq(conv.weight.value().shape(), [4, 1, 3, 3])
  let loss = @nn.cross_entropy(logits, @tensail.indices([2, 1, 0], [3]))
  let g = loss.backward()
  assert_true(g.get(x).norm_value() > 0)
  for p in model.parameters() {
    assert_true(g.get(p.value()).norm_value() > 0)
  }
}

///|
test "padding initializes to zero, reads assigned values, and receives no embedding gradient" {
  let layer = @nn.Embedding(
    5,
    2,
    padding_idx=-1,
    scale_grad_by_freq=true,
    rng=@tensail.generator(7UL),
  )
  let ids = @tensail.indices([4, 2, 2], [3])
  assert_eq(layer.forward(ids, Eval).select(0, 0).to_array(), [0, 0])
  layer.weight.assign(@tensail.ones([5, 2]))
  let y = layer.forward(ids, Train)
  assert_eq(y.to_array(), [1, 1, 1, 1, 1, 1])
  assert_eq(y.sum().backward().get(layer.weight.value()).to_array(), [
    0, 0, 0, 0, 1, 1, 0, 0, 0, 0,
  ])
}
