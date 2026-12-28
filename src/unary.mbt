///|
/// A custom elementwise operation. The derivative is evaluated at the input
/// during backward. Both functions must be pure, including across repeated passes.
pub fn Tensor::map_with_grad(
  self : Tensor,
  f : (Double) -> Double,
  derivative~ : (Double) -> Double,
) -> Tensor {
  capture_barrier("custom elementwise callback during capture")
  self.differentiable_map(f, derivative)
}

///|
fn Tensor::differentiable_map(
  self : Tensor,
  f : (Double) -> Double,
  derivative : (Double) -> Double,
) -> Tensor {
  let result = self.map_raw(f)
  if self.node is None {
    return result
  }
  let x = self.detach()
  result.with_parent(self, g => g.mul(x.map_raw(derivative)))
}

///|
fn abs_slope(x : Double) -> Double {
  if x == 0.0 {
    0.0
  } else {
    x.signum()
  }
}

///|
/// Absolute value with a zero derivative at the origin.
pub fn Tensor::abs(self : Tensor) -> Tensor {
  self.differentiable_map(x => x.abs(), abs_slope).observed(self, x => x.abs())
}

///|
/// Elementwise square.
pub fn Tensor::square(self : Tensor) -> Tensor {
  let x = self.detach()
  self
  .scalar_op(Squared)
  .with_parent(self, g => g.mul(x).scale(2.0))
  .observed(self, x => x.square())
}

///|
/// Raise each value to a constant power.
pub fn Tensor::pow(self : Tensor, exponent : Double) -> Tensor {
  if exponent == 2.0 {
    return self.square()
  }
  if exponent == 1.0 {
    return self
  }
  if exponent == 0.0 {
    let shape = self.layout.shape
    let dtype = self.dtype()
    let n = self.numel()
    return dense(Buffer::filled(n, 1.0, dtype), shape).with_parent(self, _ => {
      zeros(shape, dtype~)
    })
  }
  self.map_with_grad(x => @math.pow(x, exponent), derivative=x => {
    exponent * @math.pow(x, exponent - 1.0)
  })
}

///|
/// Natural exponential.
pub fn Tensor::exp(self : Tensor) -> Tensor {
  let out = vec_exp(self)
  out.with_parent(self, g => g.mul(out)).observed(self, x => x.exp())
}

///|
/// Compute exp(x) - 1 accurately around zero.
pub fn Tensor::expm1(self : Tensor) -> Tensor {
  let out = vec_expm1(self)
  let x = self.detach()
  out.with_parent(self, g => g.mul(x.exp()))
}

///|
/// Natural logarithm.
pub fn Tensor::log(self : Tensor) -> Tensor {
  let x = self.detach()
  vec_log(self).with_parent(self, g => g.div(x)).observed(self, x => x.log())
}

///|
/// Compute log(1 + x) accurately around zero.
pub fn Tensor::log1p(self : Tensor) -> Tensor {
  let x = self.detach()
  vec_log1p(self).with_parent(self, g => g.div(x.shift(1.0)))
}

///|
/// Nonnegative square root. Negative inputs yield NaN.
pub fn Tensor::sqrt(self : Tensor) -> Tensor {
  let out = self.scalar_op(Root)
  out
  .with_parent(self, g => g.div(out).scale(0.5))
  .observed(self, x => x.sqrt())
}

///|
/// Reciprocal square root.
pub fn Tensor::rsqrt(self : Tensor) -> Tensor {
  let out = self.map_raw(x => 1.0 / x.sqrt())
  out.with_parent(self, g => g.mul(out.map_raw(y => -0.5 * y * y * y)))
}

///|
/// Elementwise multiplicative inverse.
pub fn Tensor::reciprocal(self : Tensor) -> Tensor {
  let out = self.map_raw(x => 1.0 / x)
  out.with_parent(self, g => g.mul(out.square()).neg())
}

///|
/// Sine in radians.
pub fn Tensor::sin(self : Tensor) -> Tensor {
  let x = self.detach()
  vec_sin(self).with_parent(self, g => g.mul(x.cos()))
}

///|
/// Cosine in radians.
pub fn Tensor::cos(self : Tensor) -> Tensor {
  let x = self.detach()
  vec_cos(self).with_parent(self, g => g.mul(x.sin()).neg())
}

///|
/// Restrict values to a closed interval. Both endpoints pass the gradient.
pub fn Tensor::clamp(
  self : Tensor,
  low : Double,
  high : Double,
) -> Tensor raise TensorError {
  check_limits(low, high)
  self.clamp_valid(low, high)
}

///|
fn check_limits(low : Double, high : Double) -> Unit raise TensorError {
  guard low <= high else {
    raise InvalidArgument("expected low <= high for clamp")
  }
}

///|
fn clamp_slope(x : Double, low : Double, high : Double) -> Double {
  if x >= low && x <= high {
    1.0
  } else {
    0.0
  }
}

///|
fn Tensor::clamp_valid(self : Tensor, low : Double, high : Double) -> Tensor {
  self
  .differentiable_map(
    x => if x < low { low } else if x > high { high } else { x },
    x => clamp_slope(x, low, high),
  )
  .observed(self, x => x.pointwise(Clamp(low, high)))
}
