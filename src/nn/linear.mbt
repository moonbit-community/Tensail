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
  let bound = 1.0 / in_features.to_double().sqrt()
  let weight = Parameter(
    @tensail.rand(
      [out_features, in_features],
      low=-bound,
      high=bound,
      dtype~,
      rng?,
    ),
  )
  let b = if bias {
    Some(
      Parameter(
        @tensail.rand([out_features], low=-bound, high=bound, dtype~, rng?),
      ),
    )
  } else {
    None
  }
  { weight, bias: b, }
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
