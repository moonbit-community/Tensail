///|
/// Compare identical objectives and update rules. Data stays on device for
/// both Metal paths. The split version moves gradients and weights only.
#cfg(target="native")
test "AdamW training across the host/device boundary" (b : @bench.T) {
  guard @tensail.metal_metrics() is Some(_) else { return }
  for (batch, width) in [(32, 64), (256, 512), (512, 1024)] {
    let name = "\{batch}x\{width}"
    let rng = @tensail.generator(301UL)
    let shape = [batch, width]
    let spec = shape.map(n => @tensail.Fixed(n))
    let x = try! @tensail.randn(shape, rng~)
    let target = x.tanh()
    let data = [try! x.to_metal(), try! target.to_metal()]
    fn make_model() -> @nn.Sequential {
      let init = @tensail.generator(507UL)
      @nn.Sequential([
        try! @nn.Linear(width, width, rng=init),
        @nn.SiLU,
        try! @nn.Linear(width, width, rng=init),
      ])
    }
    let cpu = make_model()
    let host = try! @optim.adamw(cpu.parameters())
    b.bench(name="\{name} CPU", () => {
      let y = try! cpu.forward(x, Train)
      let loss = try! @nn.mse_loss(y, target)
      b.keep(try! host.backward_step(loss, max_norm=1))
    })
    let split = make_model()
    let params = split.parameters()
    let optimizer = try! @optim.adamw(params)
    let loss = try! @tensail.capture([x, target] + params.map(p => p.value()), xs => {
      [@nn.mse_loss(split.forward(xs[0], Train), xs[1])]
    })
    let compiled = try! loss.with_gradients([2, 3, 4, 5]).metal()
    b.bench(name="\{name} Metal VJP + CPU", () => {
      let inputs = data + params.map(p => try! p.value(mode=Eval).to_metal())
      let out = try! compiled.run(inputs)
      b.keep(try! out[0].download().item())
      let grads = out[1:].map(g => try! g.download())
      b.keep(try! optimizer.step_tensors(grads, max_norm=1))
    })
    let model = make_model()
    let opt = try! @optim.adamw(model.parameters())
    let session = try! opt.metal(
      [spec, spec],
      xs => @nn.mse_loss(model.forward(xs[0], Train), xs[1]),
      max_norm=1,
    )
    let group = Array::make(8, data)
    b.keep(try! session.run(group))
    b.bench(name="\{name} Metal step", () => b.keep(try! session.step(data)))
    b.bench(name="\{name} Metal run(8)", () => b.keep(try! session.run(group)))
  }
}
