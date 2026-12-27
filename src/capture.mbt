///|
/// Capture is synchronous and local to one MoonBit runtime. Only the short
/// recording scope holds real tensors; plans contain instructions and shapes.
/// Search by object identity, never by buffer (two views may share storage).
priv struct Recorder {
  graph : Graph
  samples : Array[Tensor]
  mut error : String?
}

///|
let recording : @ref.Ref[Recorder?] = @ref.Ref(None)

///|
fn Recorder::find(self : Recorder, value : Tensor) -> Expr? {
  if value.trace is Some(expr) && physical_equal(self.graph, expr.graph) {
    return Some(expr)
  }
  // Only a closure over original samples (not a positional argument)
  // needs this scan. Tied storage alone never establishes identity.
  let mut found : Expr? = None
  for i, sample in self.samples {
    if physical_equal(value, sample) {
      if found is Some(_) {
        return None
      }
      found = Some({ graph: self.graph, id: self.graph.inputs[i], })
    }
  }
  found
}

///|
fn Recorder::require(self : Recorder, value : Tensor) -> Expr raise TensorError {
  guard self.find(value) is Some(expr) else {
    raise CaptureError(
      "unsupported operation or tensor missing from the capture inputs",
    )
  }
  expr
}

///|
/// Evaluate a compound operator normally while recording only its public
/// semantics. Do not expose internal views or saved autograd values.
fn Recorder::eager(
  self : Recorder,
  compute : () -> Tensor raise TensorError,
) -> Tensor raise TensorError {
  recording.val = None
  defer {
    recording.val = Some(self)
  }
  compute()
}

///|
fn recorded(value : Tensor, expr : Expr) -> Tensor {
  // Reverse edges belong to the replay. Recording the forward must not
  // retain an eager tape or change the user's leaf.
  { ..value, node: None, trace: Some(expr), }
}

///|
/// Fill literals share the plan's execution dtype. A traced constructor
/// must agree with it, including when the constant is itself an output.
fn Tensor::constant(self : Tensor, value : Double) -> Tensor {
  guard recording.val is Some(r) else { return self }
  let dtype = if r.samples.is_empty() { F32 } else { r.samples[0].buf.dtype() }
  if self.node is Some(_) {
    capture_barrier("pass trainable constants as capture inputs")
  } else if self.buf.dtype() != dtype {
    capture_barrier("constant precision differs from capture inputs")
  } else {
    return recorded(self, r.graph.record(Fill(value), [], self.layout.shape))
  }
  self
}

///|
#inline
fn Tensor::observed(
  self : Tensor,
  input : Tensor,
  apply : (Expr) -> Expr,
) -> Tensor {
  if recording.val is Some(r) && r.find(input) is Some(x) {
    return recorded(self, apply(x))
  }
  self
}

///|
/// Some host reads are infallible APIs. A sticky error makes the entire
/// capture fail even if the callback ignores a read or catches an error.
fn capture_barrier(message : String) -> Unit {
  if recording.val is Some(r) && r.error is None {
    r.error = Some(message)
  }
}

///|
fn capture_forbidden(message : String) -> Unit raise TensorError {
  if recording.val is Some(_) {
    capture_barrier(message)
    raise CaptureError(message)
  }
}

///|
/// Run a pure Tensor function once and compile its tensor operations.
/// Inputs are positional. A unique sample can also be read through a
/// closure, for instance by a module reading its current parameter leaves.
/// Only branch on shapes. Host data reads, nested capture and unregistered
/// dependencies are rejected. Avoid side effects and mutable closure state.
pub fn capture(
  samples : ArrayView[Tensor],
  forward : (Array[Tensor]) -> Array[Tensor] raise TensorError,
) -> Plan raise TensorError {
  capture_forbidden("nested graph capture")
  let graph = Graph()
  let r : Recorder = { graph, samples: samples.to_owned(), error: None, }
  let args = Array::makei(samples.length(), i => {
    let sample = samples[i]
    check_dtype(samples[0], sample)
    let x = graph.input(sample.layout.shape)
    recorded(sample, x)
  })
  recording.val = Some(r)
  defer {
    recording.val = None
  }
  let results = forward(args)
  if r.error is Some(message) {
    raise CaptureError(message)
  }
  graph.compile(results.map(y => r.require(y)))
}

///|
/// Automatically capture one pure forward per concrete shape signature.
/// Use prepare or run to supply samples before requesting a device plan.
pub fn DynamicPlan::capture(
  spec : ArrayView[Array[Dim]],
  forward : (Array[Tensor]) -> Array[Tensor] raise TensorError,
  capacity~ : Int32 = 8,
) -> DynamicPlan raise TensorError {
  DynamicPlan::create(spec, capacity, (_, samples) => {
    guard samples is Some(xs) else {
      raise CaptureError(
        "call prepare with tensors before looking up a new capture signature",
      )
    }
    capture(xs, forward)
  })
}
