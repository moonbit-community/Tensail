///|
/// Capture is synchronous and local to one MoonBit runtime. Only the short
/// recording scope holds real tensors; plans contain instructions and shapes.
/// Search by object identity, never by buffer (two views may share storage).
priv struct Recorder {
  graph : Graph
  values : Array[(Tensor, Expr)]
  mut error : String?
}

///|
let recording : @ref.Ref[Recorder?] = @ref.Ref(None)

///|
fn Recorder::find(self : Recorder, value : Tensor) -> Expr? {
  for i = self.values.length() - 1; i >= 0; i = i - 1 {
    let (x, expr) = self.values[i]
    if physical_equal(value, x) {
      return Some(expr)
    }
  }
  None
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
fn Recorder::save(self : Recorder, value : Tensor, expr : Expr) -> Tensor {
  self.values.push((value, expr))
  value
}

///|
#inline
fn Tensor::observed(
  self : Tensor,
  input : Tensor,
  apply : (Expr) -> Expr,
) -> Tensor {
  if recording.val is Some(r) && r.find(input) is Some(x) {
    return r.save(self, apply(x))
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
  let r : Recorder = { graph, values: [], error: None, }
  let args = Array::makei(samples.length(), i => {
    let sample = samples[i]
    check_dtype(samples[0], sample)
    let x = graph.input(sample.layout.shape)
    let mut unique = true
    for j, other in samples {
      if i != j && physical_equal(other, sample) {
        unique = false
        break
      }
    }
    // Duplicate arguments must remain independently bindable at replay.
    let arg = if unique { sample } else { { ..sample, node: sample.node, } }
    r.save(arg, x)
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
