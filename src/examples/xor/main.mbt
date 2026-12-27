///|
/// Two inputs, one hidden layer and a pair of class scores. The examples and
/// labels stay outside the graph. Each forward pass reads fresh parameters.
fn train(seed : UInt64) -> (Double, Double, Array[Int32]) raise @ts.TensorError {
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
  for _ in 0..<150 {
    let logits = network.forward(inputs, Train)
    let loss = @nn.cross_entropy(logits, labels)
    ignore(optimizer.step(loss.backward()))
  }
  let output = network.forward(inputs, Eval)
  let loss = @nn.cross_entropy(output, labels).item()
  (start, loss, output.argmax(axis=-1).to_array())
}

///|
fn main {
  let (start, loss, predictions) = try! train(42UL)
  println("XOR cross entropy \{start} -> \{loss}")
  debug(predictions)
}
