///|
using @tensail {type Tensor, type TensorError, type DType}

///|
/// Training tracks parameters and enables stochastic layers. Eval reads
/// detached parameters and disables dropout. Tracked inputs remain tracked.
#derive(Debug, Eq)
pub(all) enum Mode {
  Train
  Eval
}

///|
/// A parameter owns the current leaf. An update replaces it, leaving existing
/// graphs and exported tensors valid snapshots of the preceding step.
struct Parameter {
  mut current : Tensor
}

///|
/// Start a new parameter independent of the initializer's graph.
pub fn Parameter::Parameter(initial : Tensor) -> Parameter {
  { current: initial.detach().track(), }
}

///|
/// Read the current trainable leaf, or a detached view in evaluation mode.
pub fn Parameter::value(self : Parameter, mode~ : Mode = Train) -> Tensor {
  match mode {
    Train => self.current
    Eval => self.current.detach()
  }
}

///|
/// Replace the parameter without mutating previously constructed graphs.
pub fn Parameter::assign(
  self : Parameter,
  value : Tensor,
) -> Unit raise TensorError {
  check_parameter(self, value)
  self.current = value.detach().track()
}

///|
fn check_parameter(p : Parameter, t : Tensor) -> Unit raise TensorError {
  guard p.current.dtype() == t.dtype() else {
    raise @tensail.DTypeError("parameter precision changed")
  }
  guard p.current.shape() == t.shape() else {
    raise @tensail.ShapeError("parameter shape changed")
  }
}

///|
/// A single-input layer. Implement this trait for custom modules used in Sequential.
pub(open) trait Module {
  fn forward(Self, Tensor, Mode) -> Tensor raise TensorError
  fn parameters(Self) -> Array[Parameter]
}

///|
/// Compose heterogeneous layers and preserve parameter order.
struct Sequential {
  layers : Array[&Module]
}

///|
/// Build a feed-forward network.
pub fn Sequential::Sequential(layers : ArrayView[&Module]) -> Sequential {
  { layers: layers.to_owned(), }
}

///|
pub impl Module for Sequential with fn forward(self, x, mode) {
  let mut result = x
  for layer in self.layers {
    result = layer.forward(result, mode)
  }
  result
}

///|
/// A tied parameter appears once, in first-use order.
pub impl Module for Sequential with fn parameters(self) {
  let result = []
  for layer in self.layers {
    for p in layer.parameters() {
      if !result.any(q => physical_equal(q, p)) {
        result.push(p)
      }
    }
  }
  result
}

///|
/// Built-in parameter-free layers.
#derive(Debug, Eq)
pub(all) enum Activation {
  ReLU
  Tanh
  Sigmoid
  SiLU
  GELU
  Softmax
  LogSoftmax
  Flatten
}

///|
pub impl Module for Activation with fn forward(self, x, _mode) {
  match self {
    ReLU => x.relu()
    Tanh => x.tanh()
    Sigmoid => x.sigmoid()
    SiLU => x.silu()
    GELU => x.gelu()
    Softmax => x.softmax()
    LogSoftmax => x.log_softmax()
    Flatten => x.flatten(start=1)
  }
}

///|
pub impl Module for Activation with fn parameters(_) {
  []
}

///|
pub extend Sequential with Module::{forward, parameters}

///|
pub extend Activation with Module::{forward, parameters}
