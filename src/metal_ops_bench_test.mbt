///|
#cfg(target="native")
test "Metal embeddings and repeated-token gradients" (b : @bench.T) {
  guard @tensail.metal_metrics() is Some(_) else { return }
  let table = bench_input(8192, 64)
  let bias = try! @tensail.ones([64])
  let tokens = try! @tensail.indices(Array::makei(1024, i => i * 271 % 631), [
    16, 64,
  ])
  let g = @tensail.Graph()
  let x = try! g.input(table.shape())
  let ids = try! g.index_input(tokens.shape())
  let y = try! x.embedding(ids).add(g.input([64])).relu().dropout(0.25)
  let key = @tensail.RandomKey(204UL)
  measure_graph(
    b,
    "embedding",
    try! g.compile([y]),
    [table, bias],
    indices=[tokens],
    key~,
  )
  measure_graph(
    b,
    "embedding mean",
    try! g.compile([y.mean(axis=1)]),
    [table, bias],
    indices=[tokens],
    key~,
  )
  let joint = try! g.compile([y.mean()]).with_gradients([0])
  measure_graph(
    b,
    "embedding VJP",
    joint,
    [table, bias],
    indices=[tokens],
    key~,
  )
}

///|
#cfg(target="native")
test "Metal convolution, bias, activation and both adjoints" (b : @bench.T) {
  guard @tensail.metal_metrics() is Some(_) else { return }
  for
    (name, channels, filters, groups, hw) in [
      ("conv small", 1, 16, 1, 8),
      ("conv dense", 32, 64, 1, 32),
      ("conv depthwise", 32, 32, 32, 32),
    ] {
    let args = try! [
      @tensail.ones([8, channels, hw, hw]),
      @tensail.ones([filters, channels / groups, 3, 3]).scale(0.005),
      @tensail.ones([filters]),
    ]
    let g = @tensail.Graph()
    let xs = args.map(x => try! g.input(x.shape()))
    let y = try! xs[0].conv2d(xs[1], bias=xs[2], padding=(1, 1), groups~).relu()
    measure_graph(b, name, try! g.compile([y]), args)
    let joint = try! g.compile([y.mean()]).with_gradients([0, 1, 2])
    measure_graph(b, name + " VJP", joint, args)
  }
}

///|
#cfg(target="native")
test "Metal pointwise dropout and random sampling" (b : @bench.T) {
  guard @tensail.metal_metrics() is Some(_) else { return }
  let shape = [1024, 1024]
  let g = @tensail.Graph()
  let x = try! g.input(shape)
  let y = try! x.relu().dropout(0.2).add(g.randn(shape))
  let key = @tensail.RandomKey(789UL)
  measure_graph(
    b,
    "dropout + normal",
    try! g.compile([y]),
    [bench_input(1024, 1024)],
    key~,
  )
}

///|
#cfg(target="native")
test "Metal mixed projections with a private activation" (b : @bench.T) {
  guard @tensail.metal_metrics() is Some(_) else { return }
  let inputs = [
    bench_input(512, 128),
    bench_input(512, 128),
    try! @tensail.ones([512]),
    bench_input(512, 128),
  ]
  let g = @tensail.Graph()
  let xs = inputs.map(x => try! g.input(x.shape()))
  let hidden = try! xs[0].linear(xs[1], bias=xs[2]).relu().dropout(0.2)
  let plan = try! g.compile([hidden.matmul(xs[3])]).autocast(F16)
  measure_graph(
    b,
    "FP16 projection",
    plan,
    inputs,
    key=@tensail.RandomKey(314UL),
  )
}

///|
#cfg(target="native")
test "Metal indexed log-softmax loss and gradient" (b : @bench.T) {
  guard @tensail.metal_metrics() is Some(_) else { return }
  let labels = try! @tensail.indices(
    Array::makei(256, i => (i * 131 + 17) % 8192),
    [256, 1],
  )
  let g = @tensail.Graph()
  let logits = try! g.input([256, 8192])
  let targets = try! g.index_input(labels.shape())
  let loss = try! logits.log_softmax().gather(-1, targets).scale(-1).mean()
  let joint = try! g.compile([loss]).with_gradients([0])
  measure_graph(b, "indexed loss VJP", joint, [bench_input(256, 8192)], indices=[
    labels,
  ])
}
