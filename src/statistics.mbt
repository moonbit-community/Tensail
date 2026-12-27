///|
/// Use a centered second pass in Float64, even for Float32 storage. This avoids
/// cancellation in E[x²] - E[x]² and rounding the mean to a Float32 endpoint.
fn Tensor::dispersion(
  self : Tensor,
  axes : Array[Int32],
  correction : Int32,
  keepdim : Bool,
  root : Bool,
) -> Tensor raise TensorError {
  let plan = reduction(self.layout, axes)
  let n = plan.inner.len
  guard correction >= 0 && correction < n else {
    raise InvalidArgument(
      "correction must be nonnegative and smaller than the sample count",
    )
  }
  let x = self.detach().cast(F64)
  let centered = x.sub(x.mean_axes(axes, keepdim=true))
  let denom = (n - correction).to_double()
  let variance = centered.square().sum_axes(axes, keepdim~).scale(1.0 / denom)
  let statistic = if root { variance.sqrt() } else { variance }
  let dtype = self.dtype()
  let keep = plan.keep
  statistic
  .cast(dtype)
  .with_parent(self, g => {
    let upstream = g.cast(F64).reshape(keep)
    let factor = if root {
      let inverse = statistic.map_raw(s => if s == 0.0 { 0.0 } else { 1.0 / s })
      upstream.mul(inverse.reshape(keep)).scale(1.0 / denom)
    } else {
      upstream.scale(2.0 / denom)
    }
    centered.mul(factor).cast(dtype)
  })
}

///|
/// Population variance. Set correction=1 for the sample variance.
pub fn Tensor::variance(
  self : Tensor,
  axis? : Int32,
  correction~ : Int32 = 0,
  keepdim~ : Bool = false,
) -> Tensor raise TensorError {
  self.dispersion(selected_axes(self.rank(), axis), correction, keepdim, false)
}

///|
/// Population standard deviation. Constant slices have zero gradient.
pub fn Tensor::std(
  self : Tensor,
  axis? : Int32,
  correction~ : Int32 = 0,
  keepdim~ : Bool = false,
) -> Tensor raise TensorError {
  self.dispersion(selected_axes(self.rank(), axis), correction, keepdim, true)
}

///|
/// Euclidean norm of all elements as a scalar. Rescale to avoid overflowing
/// on large finite values or losing all contributions to underflow.
pub fn Tensor::l2_norm(self : Tensor) -> Tensor {
  let norm = self.norm_value()
  let result = scalar(norm, dtype=self.dtype())
  let x = self.detach()
  result.with_parent(self, g => {
    if norm == 0.0 {
      zeros(x.layout.shape, dtype=x.dtype())
    } else {
      let upstream = g.item()
      x.map_raw(v => v / norm * upstream)
    }
  })
}

///|
/// Euclidean norm without building a graph, returned in double precision.
pub fn Tensor::norm_value(self : Tensor) -> Double {
  capture_barrier("host read during capture (norm_value)")
  // Even the square of the smallest Float32 subnormal and the sum of
  // Int.MAX_VALUE squared Float32 maxima fit in the Double exponent range.
  if self.is_contiguous() && self.buf is Singles(data) {
    return sum_span(
      data.mut_view(),
      self.layout.offset,
      self.numel(),
      true,
      0.0,
    ).sqrt()
  }
  let mut scale = 0.0
  let mut sum = 0.0
  for i in 0..<self.numel() {
    let v = self.buf.read(self.layout.position(i)).abs()
    if !v.is_finite() {
      return v
    }
    if v > scale {
      let r = scale / v
      sum = 1.0 + sum * r * r
      scale = v
    } else if v > 0.0 {
      let r = v / scale
      sum += r * r
    }
  }
  scale * sum.sqrt()
}
