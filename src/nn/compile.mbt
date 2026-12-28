///|
/// Only the current published leaf and its device copy are cached.
/// A Parameter.assign creates a new leaf even when storage is shared.
priv struct Uploaded {
  leaf : Tensor
  value : @tensail.MetalTensor
}

///|
/// A module compiled in one mode. Shapes are specialized on first use;
/// parameter values remain positional arguments at every replay.
struct CompiledModule {
  params : Array[Parameter]
  mode : Mode
  program : @tensail.DynamicPlan
  uploaded : Array[Uploaded?]
  compact : Array[Int32]
}

///|
/// Capture a forward. Stochastic plans require an explicit replay key.
/// Keep module structure and parameter order stable. Changing parameter
/// values does not invalidate a plan.
pub fn compile(
  model : &Module,
  input : ArrayView[@tensail.Dim],
  mode~ : Mode = Eval,
  capacity~ : Int32 = 8,
  autocast? : DType,
) -> CompiledModule raise TensorError {
  let params = model.parameters().copy()
  let spec = [input.to_owned()]
  for p in params {
    spec.push(p.value().shape().map(d => @tensail.Fixed(d)))
  }
  let program = @tensail.DynamicPlan::capture(
    spec,
    xs => [model.forward(xs[0], mode)],
    capacity~,
  )
  let program = match autocast {
    None => program
    Some(dtype) => program.autocast(dtype)
  }
  let compact = if autocast is Some(_) {
    Array::makei(params.length(), i => i + 1)
  } else {
    []
  }
  {
    params,
    program,
    mode,
    compact,
    uploaded: Array::make(params.length(), None),
  }
}

///|
fn CompiledModule::inputs(self : CompiledModule, x : Tensor) -> Array[Tensor] {
  let inputs = [x]
  for p in self.params {
    inputs.push(p.value())
  }
  inputs
}

///|
/// Return a fixed-shape plan with the data argument first, followed by
/// current leaves in Module.parameters order. No input data is baked in.
pub fn CompiledModule::prepare(
  self : CompiledModule,
  x : Tensor,
) -> @tensail.Plan raise TensorError {
  self.program.prepare(self.inputs(x))
}

///|
/// Execute on host tensors, preserving eager gradients in training mode.
pub fn CompiledModule::forward(
  self : CompiledModule,
  x : Tensor,
  key? : @tensail.RandomKey,
) -> Tensor raise TensorError {
  self.program.run(self.inputs(x), key?)[0]
}

///|
/// Evaluate a prepared input shape on Metal. Unchanged parameters stay
/// resident across replays and shape changes. Use a joint VJP for training.
pub fn CompiledModule::forward_metal(
  self : CompiledModule,
  x : @tensail.MetalTensor,
  key? : @tensail.RandomKey,
) -> @tensail.MetalTensor raise TensorError {
  guard self.mode == Eval else {
    raise @tensail.GradientError("forward_metal requires an evaluation module")
  }
  let shapes = [x.shape()]
  for p in self.params {
    guard p.value().dtype() == F32 else {
      raise @tensail.DTypeError(
        "Metal module replay requires Float32 model parameters",
      )
    }
    shapes.push(p.value().shape())
  }
  let executable = self.program.metal(shapes, compact=self.compact)
  let formats = executable.input_dtypes()
  let args = [x]
  for i, p in self.params {
    let leaf = p.value()
    if self.uploaded[i] is Some(cached) &&
      physical_equal(cached.leaf, leaf) &&
      cached.value.dtype() == formats[i + 1] {
      args.push(cached.value)
    } else {
      let value = leaf.detach().cast(formats[i + 1]).to_metal()
      self.uploaded[i] = Some({ leaf, value, })
      args.push(value)
    }
  }
  executable.run(args, key?)[0]
}

///|
/// Host and device plan cache statistics.
pub fn CompiledModule::stats(self : CompiledModule) -> @tensail.CacheStats {
  self.program.stats()
}

///|
/// Release plan references and resident parameter copies.
pub fn CompiledModule::clear_cache(self : CompiledModule) -> Unit {
  self.program.clear_cache()
  for i in 0..<self.uploaded.length() {
    self.uploaded[i] = None
  }
}
