///|
/// UCI Optical Recognition of Handwritten Digits, preprocessed 8 by 8 files.
/// Each feature counts the active pixels of a 4 by 4 block.
async fn load_digits(path : String, rows : Int32) -> (@ts.Tensor, Array[Int32]) {
  let pixels = []
  let labels = []
  for line in @fs.read_lines(path) {
    let fields = line.trim().split(",").to_array()
    guard fields.length() == 65 else {
      raise @ts.InvalidArgument("expected 64 pixels and one label in \{path}")
    }
    for field in fields[:64] {
      let x = @string.parse_int(field)
      guard x >= 0 && x <= 16 else {
        raise @ts.InvalidArgument("pixel outside [0, 16] in \{path}")
      }
      pixels.push(x.to_double() / 16.0)
    }
    let digit = @string.parse_int(fields[64])
    guard digit >= 0 && digit < 10 else {
      raise @ts.InvalidArgument("invalid digit in \{path}")
    }
    labels.push(digit)
  }
  guard labels.length() == rows else {
    raise @ts.InvalidArgument("expected \{rows} examples in \{path}")
  }
  (@ts.tensor(pixels, [rows, 64]), labels)
}

///|
fn classifier(
  seed : UInt64,
  cnn : Bool,
) -> @nn.Sequential raise @ts.TensorError {
  let rng = @ts.generator(seed)
  if cnn {
    return @nn.Sequential([
      @nn.Conv2d(1, 16, (3, 3), padding=(1, 1), rng~),
      @nn.ReLU,
      @nn.MaxPool2d((2, 2)),
      @nn.Conv2d(16, 32, (3, 3), padding=(1, 1), rng~),
      @nn.ReLU,
      @nn.Flatten,
      @nn.Dropout(0.2),
      @nn.Linear(32 * 4 * 4, 10, rng~),
    ])
  }
  @nn.Sequential([
    @nn.Linear(64, 128, rng~),
    @nn.LayerNorm([128]),
    @nn.SiLU,
    @nn.Linear(128, 64, rng~),
    @nn.SiLU,
    @nn.Linear(64, 10, rng~),
  ])
}

///|
const BATCH = 128

///|
fn train(
  model : @nn.Sequential,
  opt : @optim.Optimizer,
  batches : ArrayView[Array[@ts.MetalTensor]],
  targets : ArrayView[Array[@ts.MetalIndices]],
  spec : Array[@ts.Dim],
  precision : @ts.DType?,
  key? : @ts.RandomKey,
) -> @optim.MetalTrainer raise @ts.TensorError {
  let trainer = opt.metal_indexed(
    [spec],
    [[spec[0]]],
    (xs, ids) => @nn.cross_entropy(model.forward(xs[0], Train), ids[0]),
    max_norm=1.0,
    autocast?=precision,
    key?,
  )
  for _ in 0..<10 {
    ignore(trainer.run(batches, indices=targets))
  }
  trainer
}

///|
async fn main {
  let (dir, cnn) = match @env.args() {
    [_, dir] => (dir, false)
    [_, dir, "--cnn"] => (dir, true)
    _ => {
      println("Usage: digits DIRECTORY_WITH_OPTDIGITS_FILES [--cnn]")
      @env.exit(2)
    }
  }
  guard @ts.metal_metrics() is Some(_) else {
    println("Set TENSAIL_METAL to the absolute path of the Metal graph plugin.")
    @env.exit(1)
  }
  let (images, digits) = load_digits(dir + "/optdigits.tra", 3823)
  let images = if cnn { images.reshape([-1, 1, 8, 8]) } else { images }
  let targets = []
  let batches = []
  // Keep the smaller last batch. A single shape contract covers both sizes.
  for i = 0; i < digits.length(); i = i + BATCH {
    let n = BATCH.min(digits.length() - i)
    batches.push([images.narrow(0, i, n).to_metal()])
    targets.push([@ts.indices(digits[i:i + n], [n]).to_metal()])
  }
  let (held, labels) = load_digits(dir + "/optdigits.tes", 1797)
  let held = if cnn { held.reshape([-1, 1, 8, 8]) } else { held }
  let spec = [@ts.Bounded("batch", 1, BATCH)]
  for d in held.shape()[1:] {
    spec.push(Fixed(d))
  }
  let input = held.to_metal()
  for seed in [7UL, 42UL, 257UL] {
    for
      (name, precision) in [
        ("FP32", None),
        ("FP16", Some(@ts.F16)),
        ("BF16", Some(@ts.BF16)),
      ] {
      let model = classifier(seed, cnn)
      let opt = @optim.adamw(model.parameters(), lr=0.003, weight_decay=0.01)
      if precision == Some(F16) {
        opt.enable_loss_scaling(initial=128, growth_interval=200)
      }
      let key = if cnn { Some(@ts.RandomKey(seed)) } else { None }
      train(model, opt, batches, targets, spec, precision, key?).sync()
      // A checkpoint also restores the next dropout counter.
      let resumed = classifier(0UL, cnn)
      let optimizer = @optim.restore(resumed.parameters(), opt.checkpoint())
      let session = train(resumed, optimizer, batches, targets, spec, precision)
      // Evaluate the current device weights in Float32 before syncing.
      let eval = @nn.compile(
        resumed,
        [@ts.Symbol("batch")] + spec[1:].to_owned(),
      )
      let logits = eval
        .prepare(held)
        .metal()
        .run([input] + session.parameters())[0]
      let predictions = logits.argmax(axis=-1).download().to_array()
      let mut correct = 0
      for i, label in labels {
        if label == predictions[i] {
          correct += 1
        }
      }
      println(
        "\{name} seed \{seed}, \{session.step_count()} updates, \{correct}/\{labels.length()} correct",
      )
    }
  }
}
