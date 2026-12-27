///|
/// Dense layer with weights [out_features, in_features].
pub struct Linear {
  weight : Parameter
  bias : Parameter?
}

///|
/// Initialize uniformly in ±1/sqrt(in_features). Supply a shared random stream
/// for reproducible multi-layer initialization.
pub fn Linear::Linear(
  in_features : Int32,
  out_features : Int32,
  bias~ : Bool = true,
  dtype~ : DType = F32,
  rng? : @random.Rand,
) -> Linear raise TensorError {
  guard in_features > 0 && out_features > 0 else {
    raise @tensail.ShapeError("linear features must be positive")
  }
  let (weight, bias) = init_affine(
    [out_features, in_features],
    bias,
    dtype,
    rng,
  )
  { weight, bias, }
}

///|
/// Each output unit reads one complete trailing slice of the weight.
fn init_affine(
  shape : Array[Int32],
  bias : Bool,
  dtype : DType,
  rng : @random.Rand?,
) -> (Parameter, Parameter?) raise TensorError {
  let mut fan_in = 1.0
  for d in shape[1:] {
    fan_in *= d.to_double()
  }
  let bound = 1.0 / fan_in.sqrt()
  let weight = Parameter(
    @tensail.rand(shape, low=-bound, high=bound, dtype~, rng?),
  )
  let b = if bias {
    Some(
      Parameter(@tensail.rand([shape[0]], low=-bound, high=bound, dtype~, rng?)),
    )
  } else {
    None
  }
  (weight, b)
}

///|
pub impl Module for Linear with fn forward(self, x, mode) {
  let w = self.weight.value(mode~)
  let bias = self.bias.map(p => p.value(mode~))
  x.linear(w, bias?)
}

///|
pub impl Module for Linear with fn parameters(self) {
  match self.bias {
    None => [self.weight]
    Some(b) => [self.weight, b]
  }
}

///|
pub extend Linear with Module::{forward, parameters}
