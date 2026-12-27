///|
/// Normalize contiguous rows in three passes. The two reductions use Double
/// even for Float32 inputs. Only the normalized output and one inverse scale
/// per row are needed for the input gradient.
fn[T : Real] normalize_rows(
  input : FixedArray[T],
  offset : Int32,
  width : Int32,
  rows : Int32,
  eps : Double,
  center : Bool,
) -> (FixedArray[T], FixedArray[Double]) {
  let out = T::unsafe_output(width * rows)
  let scale = FixedArray::make(rows, 0.0)
  let src = input.mut_view()
  let dst = out.mut_view()
  for row in 0..<rows {
    let base = row * width
    let source = offset + base
    let mean = if center {
      sum_span(src, source, width, false, 0.0) / width.to_double()
    } else {
      0.0
    }
    let squares = sum_span(src, source, width, true, mean)
    let inv = 1.0 / (squares / width.to_double() + eps).sqrt()
    scale[row] = inv
    for j in 0..<width {
      dst.unsafe_set(
        base + j,
        T::narrow((src.unsafe_get(source + j).widen() - mean) * inv),
      )
    }
  }
  (out, scale)
}

///|
fn[T : Real] normalize_grad(
  y : FixedArray[T],
  scale : FixedArray[Double],
  g : FixedArray[T],
  offset : Int32,
  width : Int32,
  center : Bool,
) -> FixedArray[T] {
  let out = T::unsafe_output(y.length())
  for row, inv in scale {
    let base = row * width
    let mut mean = 0.0
    let mut dot = 0.0
    for j in 0..<width {
      let dy = g[offset + base + j].widen()
      if center {
        mean += dy
      }
      dot += dy * y[base + j].widen()
    }
    mean /= width.to_double()
    dot /= width.to_double()
    for j in 0..<width {
      let dy = g[offset + base + j].widen()
      out[base + j] = T::narrow((dy - mean - y[base + j].widen() * dot) * inv)
    }
  }
  out
}

///|
fn normalized_width(
  shape : Array[Int32],
  normalized_shape : ArrayView[Int32],
  eps : Double,
) -> Int32 raise TensorError {
  guard eps > 0 && eps.is_finite() else {
    raise InvalidArgument("epsilon must be finite and positive")
  }
  let rank = normalized_shape.length()
  let start = shape.length() - rank
  guard rank > 0 && start >= 0 && shape[start:] == normalized_shape else {
    raise ShapeError("normalized dimensions must match a nonempty shape suffix")
  }
  let width = product(normalized_shape)
  guard width > 0 else { raise ShapeError("cannot normalize an empty row") }
  width
}

///|
fn Tensor::normalize_suffix(
  self : Tensor,
  normalized_shape : ArrayView[Int32],
  eps : Double,
  center : Bool,
  adjoint? : Tensor,
) -> Tensor raise TensorError {
  let shape = self.layout.shape
  let width = normalized_width(shape, normalized_shape, eps)
  let rows = self.numel() / width
  let x = self.contiguous()
  let offset = x.layout.offset
  let (buf, scale) = match x.buf {
    Compact(kind, _) =>
      return self
        .cast(F32)
        .normalize_suffix(
          normalized_shape,
          eps,
          center,
          adjoint?=adjoint.map(g => g.cast(F32)),
        )
        .cast(kind.dtype())
    Singles(data) => {
      let (out, inverse) = normalize_rows(
        data, offset, width, rows, eps, center,
      )
      (Singles(out), inverse)
    }
    Doubles(data) => {
      let (out, inverse) = normalize_rows(
        data, offset, width, rows, eps, center,
      )
      (Doubles(out), inverse)
    }
  }
  // The symbolic reverse pass requests this pullback directly. Recomputing
  // the same statistics avoids rounding a row mean through a Float32 tensor.
  fn pullback(g : Tensor) -> Tensor raise TensorError {
    let grad = g.contiguous()
    let offset = grad.layout.offset
    let result = match (buf, grad.buf) {
      (Singles(y), Singles(dy)) =>
        Singles(normalize_grad(y, scale, dy, offset, width, center))
      (Doubles(y), Doubles(dy)) =>
        Doubles(normalize_grad(y, scale, dy, offset, width, center))
      _ => raise DTypeError("normalization gradient dtype mismatch")
    }
    dense(result, shape)
  }
  match adjoint {
    Some(g) => pullback(g)
    None => dense(buf, shape).with_parent(self, pullback)
  }
}

///|
/// Layer normalization over the specified trailing dimensions, without an
/// affine transformation. Uses the population variance.
pub fn Tensor::layer_norm(
  self : Tensor,
  normalized_shape : ArrayView[Int32],
  eps~ : Double = 1.0e-5,
) -> Tensor raise TensorError {
  let out = self.normalize_suffix(normalized_shape, eps, true)
  if recording.val is Some(r) {
    return r.save(out, r.require(self).normalize(normalized_shape, eps, true))
  }
  out
}

///|
/// Root mean square normalization without centering or affine parameters.
pub fn Tensor::rms_norm(
  self : Tensor,
  normalized_shape : ArrayView[Int32],
  eps~ : Double = 1.0e-6,
) -> Tensor raise TensorError {
  let out = self.normalize_suffix(normalized_shape, eps, false)
  if recording.val is Some(r) {
    return r.save(out, r.require(self).normalize(normalized_shape, eps, false))
  }
  out
}
