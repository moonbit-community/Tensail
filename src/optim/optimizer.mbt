///|
using @tensail {type Tensor, type TensorError, type Gradients}

///|
using @nn {type Parameter}

///|
/// Moments are detached snapshots. A candidate step builds new slots before
/// any parameter changes, so an error cannot partially apply an update.
priv enum Rule {
  Sgd(momentum~ : Double, nesterov~ : Bool, velocity~ : Array[Tensor])
  Adam(
    beta1~ : Double,
    beta2~ : Double,
    eps~ : Double,
    decoupled~ : Bool,
    first~ : Array[Tensor],
    second~ : Array[Tensor],
  )
}

///|
/// An ordered group of distinct parameters sharing an update rule.
struct Optimizer {
  params : Array[Parameter]
  masters : Map[Int32, Master]
  mut scaling : Scaling?
  mut random_key : @tensail.RandomKey?
  mut rule : Rule
  mut count : Int32
  mut lr : Double
  decay : Double
}

///|
/// Global norm is measured before clipping and weight decay.
pub struct StepStats {
  step : Int32
  grad_norm : Double
  clip_scale : Double
}

///|
fn check_rate(rate : Double) -> Unit raise TensorError {
  guard rate.is_finite() && rate >= 0.0 else {
    raise @tensail.InvalidArgument(
      "learning rate must be finite and nonnegative",
    )
  }
}

///|
fn check_group(
  params : ArrayView[Parameter],
  lr : Double,
  decay : Double,
) -> Unit raise TensorError {
  check_rate(lr)
  guard decay.is_finite() && decay >= 0.0 else {
    raise @tensail.InvalidArgument(
      "weight decay must be finite and nonnegative",
    )
  }
  guard !params.is_empty() else {
    raise @tensail.InvalidArgument("empty parameter group")
  }
  for i, p in params {
    for j in 0..<i {
      if physical_equal(p, params[j]) {
        raise @tensail.InvalidArgument("duplicate parameter in optimizer")
      }
    }
  }
}

///|
fn slots(params : ArrayView[Parameter]) -> Array[Tensor] raise TensorError {
  Array::makei(params.length(), i => {
    let p = params[i].value(mode=Eval)
    @tensail.zeros(p.shape(), dtype=compute_dtype(p.dtype()))
  })
}

///|
/// Gradient descent with optional momentum, Nesterov acceleration and L2 penalty.
pub fn sgd(
  params : ArrayView[Parameter],
  lr~ : Double,
  momentum~ : Double = 0.0,
  nesterov~ : Bool = false,
  weight_decay~ : Double = 0.0,
) -> Optimizer raise TensorError {
  check_group(params, lr, weight_decay)
  guard momentum >= 0.0 && momentum < 1.0 && (!nesterov || momentum > 0.0) else {
    raise @tensail.InvalidArgument(
      "momentum must be in [0, 1), positive for Nesterov",
    )
  }
  let velocity = if momentum == 0.0 { [] } else { slots(params) }
  {
    params: params.to_owned(),
    masters: Map([]),
    scaling: None,
    random_key: None,
    rule: Sgd(momentum~, nesterov~, velocity~),
    count: 0,
    lr,
    decay: weight_decay,
  }
}

///|
fn adaptive(
  params : ArrayView[Parameter],
  lr : Double,
  beta1 : Double,
  beta2 : Double,
  eps : Double,
  decay : Double,
  decoupled~ : Bool,
) -> Optimizer raise TensorError {
  check_group(params, lr, decay)
  guard beta1 >= 0 && beta1 < 1 && beta2 >= 0 && beta2 < 1 else {
    raise @tensail.InvalidArgument("Adam coefficients must be in [0, 1)")
  }
  guard eps > 0 && eps.is_finite() else {
    raise @tensail.InvalidArgument("invalid Adam epsilon")
  }
  // Both moments start at the same immutable zero tensors.
  let first = slots(params)
  let rule = Adam(beta1~, beta2~, eps~, decoupled~, first~, second=first)
  {
    params: params.to_owned(),
    masters: Map([]),
    scaling: None,
    random_key: None,
    rule,
    count: 0,
    lr,
    decay,
  }
}

///|
/// Adam with coupled L2 regularization.
pub fn adam(
  params : ArrayView[Parameter],
  lr~ : Double = 0.001,
  beta1~ : Double = 0.9,
  beta2~ : Double = 0.999,
  eps~ : Double = 1.0e-8,
  weight_decay~ : Double = 0.0,
) -> Optimizer raise TensorError {
  adaptive(params, lr, beta1, beta2, eps, weight_decay, decoupled=false)
}

///|
/// AdamW applies decoupled weight decay before the adaptive update.
pub fn adamw(
  params : ArrayView[Parameter],
  lr~ : Double = 0.001,
  beta1~ : Double = 0.9,
  beta2~ : Double = 0.999,
  eps~ : Double = 1.0e-8,
  weight_decay~ : Double = 0.01,
) -> Optimizer raise TensorError {
  adaptive(params, lr, beta1, beta2, eps, weight_decay, decoupled=true)
}

///|
/// Number of successful updates.
pub fn Optimizer::step_count(self : Optimizer) -> Int32 {
  self.count
}

///|
/// Current learning rate.
pub fn Optimizer::learning_rate(self : Optimizer) -> Double {
  self.lr
}

///|
/// Change learning rate without resetting optimizer state.
pub fn Optimizer::set_learning_rate(
  self : Optimizer,
  value : Double,
) -> Unit raise TensorError {
  check_rate(value)
  self.lr = value
}
