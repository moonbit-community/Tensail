///|
test "integer-only batches train an embedding with resident hard targets and roll back invalid batches" {
  guard @tensail.metal_metrics() is Some(_) else { return }
  let a = @nn.Embedding(11, 5, rng=@tensail.generator(38UL))
  let b = @nn.Embedding(11, 5, rng=@tensail.generator(38UL))
  let cpu = @optim.sgd(a.parameters(), lr=0.05, momentum=0.7)
  let opt = @optim.sgd(b.parameters(), lr=0.05, momentum=0.7)
  let trainer = opt.metal_indexed([], [[Symbol("B")], [Symbol("B")]], (_, ids) => {
    @nn.cross_entropy(b.forward(ids[0], Train), ids[1], label_smoothing=0.1)
  })
  let batches = []
  let mut loss = 0.0
  for i, n in [5, 3, 5, 5, 3] {
    let ids = @tensail.indices(Array::makei(n, k => (i + k % 3) % 11), [n])
    let targets = @tensail.indices(Array::makei(n, k => (i + k) % 5), [n])
    let y = @nn.cross_entropy(
      a.forward(ids, Train),
      targets,
      label_smoothing=0.1,
    )
    loss = y.item()
    ignore(cpu.step(y.backward()))
    batches.push([ids.to_metal(), targets.to_metal()])
  }
  let before = @tensail.metal_metrics().unwrap()
  let last = trainer.run(Array::make(batches.length(), []), indices=batches)
  let after = @tensail.metal_metrics().unwrap()
  assert_eq(after.submissions - before.submissions, 5L)
  assert_eq(after.uploaded_bytes, before.uploaded_bytes)
  assert_eq(after.downloaded_bytes - before.downloaded_bytes, 32L)
  assert_true((last.loss - loss).abs() < 1.0e-5)
  assert_eq(trainer.stats().misses, 2L)
  assert_eq(trainer.stats().hits, 3L)
  let invalid = @tensail.indices([0, 5, 1], [3]).to_metal()
  let failed = try {
    ignore(
      trainer.run([[], []], indices=[batches[0], [batches[1][0], invalid]]),
    )
    false
  } catch {
    @tensail.IndexError(_) => true
    e => raise e
  }
  assert_true(failed)
  assert_eq(trainer.step_count(), 5)
  trainer.sync()
  close(b.weight.value(), a.weight.value().to_array(), tol=1.0e-6)
}

///|
test "a mixed convolutional classifier consumes resident embeddings, data, labels and keys" {
  guard @tensail.metal_metrics() is Some(_) else { return }
  let rng = @tensail.generator(648UL)
  let table = @nn.Embedding(47, 3, padding_idx=0, scale_grad_by_freq=true, rng~)
  let model = @nn.Sequential([
    @nn.Conv2d(3, 7, (3, 3), padding=(1, 1), rng~),
    @nn.ReLU,
    @nn.MaxPool2d((2, 2)),
    @nn.Flatten,
    @nn.Dropout(0.25),
    @nn.Linear(28, 5, rng~),
  ])
  fn loss(
    xs : Array[@tensail.Tensor],
    ids : Array[@tensail.Indices],
  ) -> @tensail.Tensor raise @tensail.TensorError {
    let x = table.forward(ids[0], Train).transpose(1, 2).reshape([-1, 3, 4, 4])
    @nn.cross_entropy(model.forward(x.add(xs[0]), Train), ids[1])
  }
  let key = @tensail.RandomKey(651UL)
  let params = table.parameters() + model.parameters()
  let opt = @optim.sgd(params, lr=0.03125)
  let trainer = opt.metal_indexed(
    [[Symbol("N"), Fixed(3), Fixed(4), Fixed(4)]],
    [[Symbol("N"), Fixed(16)], [Symbol("N")]],
    loss,
    key~,
    autocast=F16,
  )
  let data = @tensail.rand([5, 3, 4, 4], rng~)
  let ids = [key.randint([5, 16], 47), key.advance().randint([5], 5)]
  let args = [data] + params.map(p => p.value())
  let host = @tensail.capture_indexed(args, ids, (xs, grids) => {
      [loss([xs[0]], grids)]
    })
    .with_gradients(Array::makei(params.length(), i => i + 1))
    .autocast(F16)
    .run(args, indices=ids, key~)
  let batch = [data.to_metal()]
  let tokens = [
    key.randint_metal([5, 16], 47),
    key.advance().randint_metal([5], 5),
  ]
  let before = @tensail.metal_metrics().unwrap()
  let r = trainer.step(batch, indices=tokens)
  let after = @tensail.metal_metrics().unwrap()
  assert_eq(after.submissions - before.submissions, 1L)
  assert_eq(after.uploaded_bytes, before.uploaded_bytes)
  assert_eq(after.downloaded_bytes - before.downloaded_bytes, 32L)
  assert_true((r.loss - host[0].item()).abs() < 1.0e-5)
  assert_eq(trainer.random_key(), Some(key.advance()))
  for i, p in trainer.parameters() {
    let expected = args[i + 1].sub(host[i + 1].scale(0.03125))
    close(p.download(), expected.to_array(), tol=2.0e-6)
  }
}
