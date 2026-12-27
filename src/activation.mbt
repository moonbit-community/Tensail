///|
/// Rectified linear unit. The derivative at zero is zero.
pub fn Tensor::relu(self : Tensor) -> Tensor {
  self.map_with_grad(x => if x < 0.0 { 0.0 } else { x }, derivative=x => {
    if x > 0.0 {
      1.0
    } else {
      0.0
    }
  })
}

///|
/// Piecewise linear activation with a configurable negative slope.
pub fn Tensor::leaky_relu(self : Tensor, slope~ : Double = 0.01) -> Tensor {
  self.map_with_grad(x => if x > 0.0 { x } else { slope * x }, derivative=x => {
    if x > 0.0 {
      1.0
    } else {
      slope
    }
  })
}

///|
/// Hyperbolic tangent.
pub fn Tensor::tanh(self : Tensor) -> Tensor {
  let out = vec_tanh(self)
  out.with_parent(self, g => g.mul(out.map_raw(y => 1.0 - y * y)))
}

///|
fn logistic(x : Double) -> Double {
  let z = @math.exp(-x.abs())
  if x >= 0.0 {
    1.0 / (1.0 + z)
  } else {
    z / (1.0 + z)
  }
}

///|
/// Logistic sigmoid without exponentiating a large positive magnitude.
pub fn Tensor::sigmoid(self : Tensor) -> Tensor {
  let out = self.map_raw(logistic)
  out.with_parent(self, g => g.mul(out.map_raw(y => y * (1.0 - y))))
}

///|
/// Evaluate log(1 + exp(x)) without overflowing.
pub fn Tensor::softplus(self : Tensor) -> Tensor {
  self.map_with_grad(
    x => x.max(0.0) + @math.ln_1p(@math.exp(-x.abs())),
    derivative=logistic,
  )
}

///|
/// Stable logarithm of the sigmoid.
pub fn Tensor::log_sigmoid(self : Tensor) -> Tensor {
  self.map_with_grad(x => x.min(0.0) - @math.ln_1p(@math.exp(-x.abs())), derivative=x => {
    logistic(-x)
  })
}

///|
/// Sigmoid linear unit, also called Swish.
pub fn Tensor::silu(self : Tensor) -> Tensor {
  self.map_with_grad(x => x * logistic(x), derivative=x => {
    let s = logistic(x)
    s * (1.0 + x * (1.0 - s))
  })
}

///|
/// Scale and cubic coefficient of the standard tanh GELU approximation.
const GELU_SCALE : Double = 0.7978845608028654

///|
const GELU_CUBIC : Double = 0.044715

///|
fn gelu_tanh(x : Double) -> Double {
  @math.tanh(GELU_SCALE * x * (1.0 + GELU_CUBIC * x * x))
}

///|
/// Gaussian error linear unit with the tanh approximation.
pub fn Tensor::gelu(self : Tensor) -> Tensor {
  self.map_with_grad(x => 0.5 * x * (1.0 + gelu_tanh(x)), derivative=x => {
    let t = gelu_tanh(x)
    if t == 1.0 {
      return 1.0
    }
    if t == -1.0 {
      return 0.0
    }
    0.5 *
    (
      1.0 +
      t +
      x * (1.0 - t * t) * GELU_SCALE * (1.0 + 3.0 * GELU_CUBIC * x * x)
    )
  })
}
