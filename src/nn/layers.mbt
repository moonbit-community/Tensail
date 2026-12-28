///|
/// Trainable per-element scale and optional bias following normalization.
pub struct LayerNorm {
  weight : Parameter
  bias : Parameter?
  priv eps : Double
}

///|
/// Normalize the trailing shape and learn an affine transformation.
pub fn LayerNorm::LayerNorm(
  shape : ArrayView[Int32],
  eps~ : Double = 1.0e-5,
  bias~ : Bool = true,
  dtype~ : DType = F32,
) -> LayerNorm raise TensorError {
  guard !shape.is_empty() && shape.all(d => d > 0) else {
    raise @tensail.ShapeError("layer norm dimensions must be positive")
  }
  guard eps.is_finite() && eps > 0 else {
    raise @tensail.InvalidArgument("invalid normalization epsilon")
  }
  let weight = Parameter(@tensail.ones(shape, dtype~))
  let b = if bias {
    Some(Parameter(@tensail.zeros(shape, dtype~)))
  } else {
    None
  }
  { weight, bias: b, eps, }
}

///|
pub impl Module for LayerNorm with fn forward(self, x, mode) {
  let w = self.weight.value(mode~)
  let y = x.layer_norm(w.shape(), eps=self.eps).mul(w)
  match self.bias {
    Some(b) => y.add(b.value(mode~))
    None => y
  }
}

///|
pub impl Module for LayerNorm with fn parameters(self) {
  match self.bias {
    Some(b) => [self.weight, b]
    None => [self.weight]
  }
}

///|
/// Root mean square normalization followed by a trainable channel scale.
pub struct RMSNorm {
  weight : Parameter
  priv eps : Double
}

///|
/// Normalize the last dimension.
pub fn RMSNorm::RMSNorm(
  width : Int32,
  eps~ : Double = 1.0e-6,
  dtype~ : DType = F32,
) -> RMSNorm raise TensorError {
  guard width > 0 else {
    raise @tensail.ShapeError("rms norm width must be positive")
  }
  guard eps.is_finite() && eps > 0 else {
    raise @tensail.InvalidArgument("invalid normalization epsilon")
  }
  { weight: Parameter(@tensail.ones([width], dtype~)), eps, }
}

///|
pub impl Module for RMSNorm with fn forward(self, x, mode) {
  let w = self.weight.value(mode~)
  x.rms_norm(w.shape(), eps=self.eps).mul(w)
}

///|
pub impl Module for RMSNorm with fn parameters(self) {
  [self.weight]
}

///|
/// Inverted dropout. Eval is the identity and consumes no random values.
struct Dropout {
  p : Double
  rng : @random.Rand?
}

///|
/// Drop elements with probability p, independently for each call.
pub fn Dropout::Dropout(
  p : Double,
  rng? : @random.Rand,
) -> Dropout raise TensorError {
  guard p >= 0.0 && p < 1.0 else {
    raise @tensail.InvalidArgument("dropout probability must be in [0, 1)")
  }
  { p, rng, }
}

///|
pub impl Module for Dropout with fn forward(self, x, mode) {
  if mode == Eval || self.p == 0.0 {
    return x
  }
  x.dropout(self.p, rng?=self.rng)
}

///|
pub impl Module for Dropout with fn parameters(_) {
  []
}

///|
/// Trainable lookup table indexed by integers.
pub struct Embedding {
  weight : Parameter
  padding_idx : Int32?
  scale_grad_by_freq : Bool
}

///|
/// Initialize a [vocabulary, width] table from a standard normal distribution.
/// A padding row starts at zero and receives no lookup gradient. Negative
/// padding_idx counts from the end. Input token IDs remain nonnegative.
pub fn Embedding::Embedding(
  vocabulary : Int32,
  width : Int32,
  padding_idx? : Int32,
  scale_grad_by_freq~ : Bool = false,
  dtype~ : DType = F32,
  rng? : @random.Rand,
) -> Embedding raise TensorError {
  guard vocabulary > 0 && width > 0 else {
    raise @tensail.ShapeError("embedding dimensions must be positive")
  }
  let padding_idx = padding_idx.map(i => {
    guard i >= -vocabulary && i < vocabulary else {
      raise @tensail.IndexError("embedding padding index out of range")
    }
    if i < 0 {
      i + vocabulary
    } else {
      i
    }
  })
  let init = @tensail.randn([vocabulary, width], dtype~, rng?)
  let weight = if padding_idx is Some(row) {
    let mask = @tensail.mask(Array::makei(vocabulary, i => i == row), [
      vocabulary, 1,
    ])
    init.masked_fill(mask, 0)
  } else {
    init
  }
  { weight: Parameter(weight), padding_idx, scale_grad_by_freq, }
}

///|
/// Lookup embeddings. The input can have any rank.
pub fn Embedding::forward(
  self : Embedding,
  ids : @tensail.Indices,
  mode : Mode,
) -> Tensor raise TensorError {
  self.weight
  .value(mode~)
  .embedding(
    ids,
    padding_idx?=self.padding_idx,
    scale_grad_by_freq=self.scale_grad_by_freq,
  )
}

///|
/// Parameters in optimizer order.
pub fn Embedding::parameters(self : Embedding) -> Array[Parameter] {
  [self.weight]
}

///|
pub extend LayerNorm with Module::{forward, parameters}

///|
pub extend RMSNorm with Module::{forward, parameters}

///|
pub extend Dropout with Module::{forward, parameters}
