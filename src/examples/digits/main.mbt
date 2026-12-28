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
fn classifier(seed : UInt64) -> @nn.Sequential raise @ts.TensorError {
  let rng = @ts.generator(seed)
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
  precision : @ts.DType?,
) -> @optim.MetalTrainer raise @ts.TensorError {
  let n = @ts.Bounded("batch", 1, BATCH)
  let trainer = opt.metal(
    [[n, Fixed(64)], [n, Fixed(10)]],
    xs => @nn.cross_entropy_probs(model.forward(xs[0], Train), xs[1]),
    max_norm=1.0,
    autocast?=precision,
  )
  for _ in 0..<10 {
    ignore(trainer.run(batches))
  }
  trainer
}

///|
async fn main {
  guard @env.args() is [_, dir] else {
    println("Usage: digits DIRECTORY_WITH_OPTDIGITS_FILES")
    @env.exit(2)
  }
  guard @ts.metal_metrics() is Some(_) else {
    println("Set TENSAIL_METAL to the absolute path of the Metal graph plugin.")
    @env.exit(1)
  }
  let (images, digits) = load_digits(dir + "/optdigits.tra", 3823)
  let targets = @ts.indices(digits, [digits.length()]).one_hot(10)
  let batches = []
  // Keep the smaller last batch. A single shape contract covers both sizes.
  for i = 0; i < digits.length(); i = i + BATCH {
    let n = BATCH.min(digits.length() - i)
    batches.push([
      images.narrow(0, i, n).to_metal(),
      targets.narrow(0, i, n).to_metal(),
    ])
  }
  let (held, labels) = load_digits(dir + "/optdigits.tes", 1797)
  let input = held.to_metal()
  for seed in [7UL, 42UL, 257UL] {
    for
      (name, precision) in [
        ("FP32", None),
        ("FP16", Some(@ts.F16)),
        ("BF16", Some(@ts.BF16)),
      ] {
      let model = classifier(seed)
      let opt = @optim.adamw(model.parameters(), lr=0.003, weight_decay=0.01)
      if precision == Some(F16) {
        opt.enable_loss_scaling(initial=128, growth_interval=200)
      }
      train(model, opt, batches, precision).sync()
      // A checkpoint includes the moments, step counter and scaler.
      let resumed = classifier(0UL)
      let optimizer = @optim.restore(resumed.parameters(), opt.checkpoint())
      let session = train(resumed, optimizer, batches, precision)
      // Evaluate the current device weights in Float32 before syncing.
      let eval = @nn.compile(resumed, [Symbol("batch"), Fixed(64)])
      let logits = eval
        .prepare(held)
        .metal()
        .run([input] + session.parameters())[0]
      let predictions = logits.download().argmax(axis=-1).to_array()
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
