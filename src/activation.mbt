///|
/// Rectified linear unit. The derivative at zero is zero.
pub fn Tensor::relu(self : Tensor) -> Tensor {
  let out = self.scalar_op(Rectify)
  out
  .with_parent(self, g => out.activation_grad(g, Rectified))
  .observed(self, x => x.relu())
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
  out
  .with_parent(self, g => out.activation_grad(g, Hyperbolic))
  .observed(self, x => x.tanh())
}

///|
fn logistic(x : Double) -> Double {
  finish_sigmoid(x, @math.exp(-x.abs()))
}

///|
fn finish_sigmoid(x : Double, z : Double) -> Double {
  if x >= 0.0 {
    1.0 / (1.0 + z)
  } else {
    z / (1.0 + z)
  }
}

///|
priv enum Smooth {
  Sigmoid
  Silu
  SiluSlope
  Gelu
  GeluSlope
}

///|
fn Smooth::gaussian(self : Smooth) -> Bool {
  self is Gelu || self is GeluSlope
}

///|
fn Smooth::finish(self : Smooth, x : Double, z : Double) -> Double {
  match self {
    Sigmoid => finish_sigmoid(x, z)
    Silu => x * finish_sigmoid(x, z)
    SiluSlope => silu_slope(x, finish_sigmoid(x, z))
    Gelu => 0.5 * x * (1.0 + z)
    GeluSlope => gelu_slope(x, z)
  }
}

///|
fn Smooth::kernel(self : Smooth) -> VectorFn {
  let is_gelu = self.gaussian()
  tiled_vector(if is_gelu { tanh_symbols } else { exp_symbols }, self, x => {
    x.map_raw(v => {
      let z = if is_gelu {
        @math.tanh(gelu_arg(v))
      } else {
        @math.exp(-v.abs())
      }
      self.finish(v, z)
    })
  })
}

///|
let vec_sigmoid : VectorFn = Smooth::Sigmoid.kernel()

///|
/// Logistic sigmoid without exponentiating a large positive magnitude.
pub fn Tensor::sigmoid(self : Tensor) -> Tensor {
  let out = vec_sigmoid(self)
  out
  .with_parent(self, g => out.activation_grad(g, Logistic))
  .observed(self, x => x.sigmoid())
}

///|
/// Evaluate log(1 + exp(x)) without overflowing.
pub fn Tensor::softplus(self : Tensor) -> Tensor {
  self
  .differentiable_map(
    x => x.max(0.0) + @math.ln_1p(@math.exp(-x.abs())),
    logistic,
  )
  .observed(self, x => x.softplus())
}

///|
/// Stable logarithm of the sigmoid.
pub fn Tensor::log_sigmoid(self : Tensor) -> Tensor {
  self
  .differentiable_map(x => x.min(0.0) - @math.ln_1p(@math.exp(-x.abs())), x => {
    logistic(-x)
  })
  .observed(self, x => x.scale(-1).softplus().scale(-1))
}

///|
let vec_silu : VectorFn = Smooth::Silu.kernel()

///|
fn silu_slope(x : Double, s : Double) -> Double {
  s * (1.0 + x * (1.0 - s))
}

///|
let vec_silu_slope : VectorFn = Smooth::SiluSlope.kernel()

///|
/// Sigmoid linear unit, also called Swish.
pub fn Tensor::silu(self : Tensor) -> Tensor {
  let x = self.detach()
  vec_silu(self)
  .with_parent(self, g => g.mul(vec_silu_slope(x)))
  .observed(self, x => x.silu())
}

///|
/// Scale and cubic coefficient of the standard tanh GELU approximation.
const GELU_SCALE : Double = 0.7978845608028654

///|
const GELU_CUBIC : Double = 0.044715

///|
fn gelu_arg(x : Double) -> Double {
  GELU_SCALE * x * (1.0 + GELU_CUBIC * x * x)
}

///|
fn gelu_slope(x : Double, t : Double) -> Double {
  if t == 1.0 {
    return 1.0
  }
  if t == -1.0 {
    return 0.0
  }
  0.5 *
  (1.0 + t + x * (1.0 - t * t) * GELU_SCALE * (1.0 + 3.0 * GELU_CUBIC * x * x))
}

///|
let vec_gelu : VectorFn = Smooth::Gelu.kernel()

///|
let vec_gelu_slope : VectorFn = Smooth::GeluSlope.kernel()

///|
/// Gaussian error linear unit with the tanh approximation.
pub fn Tensor::gelu(self : Tensor) -> Tensor {
  let x = self.detach()
  vec_gelu(self)
  .with_parent(self, g => g.mul(vec_gelu_slope(x)))
  .observed(self, x => x.gelu())
}

///|
priv enum ActivationGrad {
  Rectified
  Hyperbolic
  Logistic
}

///|
/// For these activations the derivative depends only on the output. Combine
/// it with the incoming gradient directly, without storing a second tensor.
fn[T : Real] activation_pullback(
  y : FixedArray[T],
  g : FixedArray[T],
  layout : Layout,
  op : ActivationGrad,
) -> FixedArray[T] {
  let n = layout.len
  let result = T::unsafe_output(n)
  let src = y.mut_view()
  let grad = g.mut_view()
  let dst = result.mut_view()
  let (block, stride) = layout.run()
  for base = 0; base < n; base = base + block {
    let start = layout.position(base)
    for j in 0..<block {
      let v = src.unsafe_get(base + j).widen()
      let derivative = match op {
        Rectified => if v > 0.0 { 1.0 } else { 0.0 }
        Hyperbolic => 1.0 - v * v
        Logistic => v * (1.0 - v)
      }
      dst.unsafe_set(
        base + j,
        T::narrow(derivative) * grad.unsafe_get(start + j * stride),
      )
    }
  }
  result
}

///|
/// The saved output is always a fresh dense allocation. Its adjoint may be
/// a broadcast, reversed or sliced view when coming from another operation.
fn Tensor::activation_grad(
  self : Tensor,
  gradient : Tensor,
  op : ActivationGrad,
) -> Tensor raise TensorError {
  let buf = match (self.buf, gradient.buf) {
    (Singles(y), Singles(g)) =>
      Singles(activation_pullback(y, g, gradient.layout, op))
    (Doubles(y), Doubles(g)) =>
      Doubles(activation_pullback(y, g, gradient.layout, op))
    (Compact(a, _), Compact(b, _)) if a == b =>
      return self
        .detach()
        .cast(F32)
        .activation_grad(gradient.cast(F32), op)
        .cast(a.dtype())
    _ => raise DTypeError("activation gradient precision changed")
  }
  dense(buf, self.layout.shape)
}
