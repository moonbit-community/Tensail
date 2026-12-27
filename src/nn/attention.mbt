///|
/// Scaled dot-product attention over [..., queries, width] and
/// [..., keys, width]. Value vectors can have a different width. Leading
/// dimensions broadcast and true mask entries participate. A causal mask
/// uses the upper-left diagonal and intersects any explicit mask.
pub fn scaled_dot_product_attention(
  query : Tensor,
  key : Tensor,
  value : Tensor,
  mask? : @tensail.Mask,
  causal~ : Bool = false,
  scale? : Double,
  dropout? : Dropout,
  mode~ : Mode = Eval,
) -> Tensor raise TensorError {
  guard query.rank() >= 2 &&
    key.rank() >= 2 &&
    value.rank() >= 2 &&
    query.size(-1) > 0 &&
    query.size(-1) == key.size(-1) &&
    key.size(-2) == value.size(-2) else {
    raise @tensail.ShapeError("incompatible attention dimensions")
  }
  let factor = scale.unwrap_or(1.0 / query.size(-1).to_double().sqrt())
  guard factor.is_finite() else {
    raise @tensail.InvalidArgument("attention scale must be finite")
  }
  let scores = query.scale(factor).matmul(key.t())
  let weights = match (mask, causal) {
    (None, false) => scores.softmax()
    (None, true) => scores.causal_softmax()
    (Some(m), false) => scores.masked_softmax(m)
    (Some(m), true) => {
      let triangle = @tensail.causal_mask(query.size(-2), key.size(-2))
      scores.masked_softmax(triangle.logical_and(m))
    }
  }
  let sampled = match dropout {
    Some(layer) => layer.forward(weights, mode)
    None => weights
  }
  sampled.matmul(value)
}

///|
/// Batch-first multi-head self-attention with one combined QKV projection.
pub struct SelfAttention {
  qkv : Linear
  output : Linear
  priv heads : Int32
  priv causal : Bool
  priv dropout : Dropout
}

///|
/// Initialize projections for [batch, length, width]. Dropout applies to
/// attention probabilities during training only.
pub fn SelfAttention::SelfAttention(
  width : Int32,
  heads : Int32,
  causal~ : Bool = false,
  dropout~ : Double = 0.0,
  bias~ : Bool = true,
  dtype~ : DType = F32,
  rng? : @random.Rand,
) -> SelfAttention raise TensorError {
  guard heads > 0 &&
    width > 0 &&
    width <= @int.MAX_VALUE / 3 &&
    width % heads == 0 else {
    raise @tensail.ShapeError(
      "attention width must be a positive multiple of heads",
    )
  }
  let dropout = Dropout(dropout, rng?)
  let qkv = Linear(width, 3 * width, bias~, dtype~, rng?)
  let output = Linear(width, width, bias~, dtype~, rng?)
  { qkv, output, heads, causal, dropout, }
}

///|
/// A per-batch key mask typically has shape [batch, 1, 1, length].
pub fn SelfAttention::attend(
  self : SelfAttention,
  input : Tensor,
  mode : Mode,
  mask? : @tensail.Mask,
) -> Tensor raise TensorError {
  guard input.shape() is [batch, length, width] else {
    raise @tensail.ShapeError("self-attention expects [batch, length, width]")
  }
  let parts = self.qkv
    .forward(input, mode)
    .reshape([batch, length, 3, self.heads, width / self.heads])
    .permute([2, 0, 3, 1, 4])
    .unbind()
  let y = scaled_dot_product_attention(
    parts[0],
    parts[1],
    parts[2],
    mask?,
    causal=self.causal,
    dropout=self.dropout,
    mode~,
  )
  self.output.forward(y.transpose(1, 2).reshape([batch, length, width]), mode)
}

///|
pub impl Module for SelfAttention with fn forward(self, x, mode) {
  self.attend(x, mode)
}

///|
pub impl Module for SelfAttention with fn parameters(self) {
  self.qkv.parameters() + self.output.parameters()
}

///|
pub extend SelfAttention with Module::{forward, parameters}
