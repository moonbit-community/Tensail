///|
/// Train the same two-layer classifier eagerly or as a resident Metal program.
fn train(
  seed : UInt64,
  metal~ : Bool = false,
) -> (Double, Double, Array[Int32]) raise @ts.TensorError {
  let rng = @ts.generator(seed)
  let network = @nn.Sequential([
    @nn.Linear(2, 8, rng~),
    @nn.Tanh,
    @nn.Linear(8, 2, rng~),
  ])
  let optimizer = @optim.adam(network.parameters(), lr=0.05)
  let inputs = @ts.tensor([0, 0, 0, 1, 1, 0, 1, 1], [4, 2])
  let labels = @ts.indices([0, 1, 1, 0], [4])
  let start = @nn.cross_entropy(network.forward(inputs, Eval), labels).item()
  let steps = 150
  if metal {
    let shape = [@ts.Fixed(4), @ts.Fixed(2)]
    let trainer = optimizer.metal([shape, shape], xs => {
      @nn.cross_entropy_probs(network.forward(xs[0], Train), xs[1])
    })
    let batch = [inputs.to_metal(), labels.one_hot(2).to_metal()]
    ignore(trainer.run(Array::make(steps, batch)))
    trainer.sync()
  } else {
    for _ in 0..<steps {
      let logits = network.forward(inputs, Train)
      let loss = @nn.cross_entropy(logits, labels)
      ignore(optimizer.step(loss.backward()))
    }
  }
  let output = network.forward(inputs, Eval)
  let loss = @nn.cross_entropy(output, labels).item()
  (start, loss, output.argmax(axis=-1).to_array())
}

///|
fn main {
  let metal = @env.args().contains("--metal")
  if metal && @ts.metal_metrics() is None {
    println("Set TENSAIL_METAL to the absolute path of the Metal graph plugin.")
    @env.exit(1)
  }
  let (start, loss, predictions) = try! train(42UL, metal~)
  if metal {
    let metrics = @ts.metal_metrics().unwrap()
    println("Metal completed \{metrics.completed} training commands")
  }
  println("XOR cross entropy \{start} -> \{loss}")
  debug(predictions)
}
