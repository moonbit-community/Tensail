///|
/// Draw with replacement from each final-axis row of nonnegative weights.
/// Each row must have finite values and positive total mass. The last axis
/// in the result has size count. Sample before capture and pass the result
/// as an index input. Sampling does not record gradients.
pub fn Tensor::multinomial(
  self : Tensor,
  count : Int32,
  rng? : @random.Rand,
) -> Indices raise TensorError {
  capture_forbidden("sample multinomial indices before capture")
  let width = self.size(-1)
  guard count > 0 && width > 0 else {
    raise InvalidArgument("sample and category counts must be positive")
  }
  let shape = self.shape()
  shape[self.rank() - 1] = count
  let result = FixedArray::make(checked_numel(shape), 0)
  let rows = self.numel() / width
  if rows == 0 {
    return { data: result, layout: Layout::dense(shape), }
  }
  let cdf = FixedArray::make(width, 0.0)
  let input = self.detach().contiguous()
  for row in 0..<rows {
    let start = input.layout.offset + row * width
    let mut largest = 0.0
    for i in 0..<width {
      let w = input.buf.read(start + i)
      guard w.is_finite() && w >= 0 else {
        raise InvalidArgument(
          "multinomial weights must be finite and nonnegative",
        )
      }
      largest = largest.max(w)
    }
    guard largest > 0 else {
      raise InvalidArgument("zero multinomial weight sum")
    }
    // Rescale before summing. Finite Double weights can overflow in aggregate.
    let mut sum = 0.0
    let mut last = 0
    for i in 0..<width {
      let prev = sum
      sum += input.buf.read(start + i) / largest
      cdf[i] = sum
      if sum > prev {
        last = i
      }
    }
    for j in 0..<count {
      let threshold = uniform(rng) * sum
      let mut left = 0
      let mut right = last
      while left < right {
        let middle = left + (right - left) / 2
        if cdf[middle] > threshold {
          right = middle
        } else {
          left = middle + 1
        }
      }
      result[row * count + j] = left
    }
  }
  { data: result, layout: Layout::dense(shape), }
}

///|
/// Append a class axis, placing a one at each class index and zeros elsewhere.
pub fn Indices::one_hot(
  self : Indices,
  classes : Int32,
  dtype~ : DType = F32,
) -> Tensor raise TensorError {
  if recording.val is Some(r) {
    let expr = r.require_indices(self).one_hot(classes)
    guard r.dtype() == dtype else {
      raise CaptureError("one_hot precision differs from capture inputs")
    }
    return r.placeholder(expr)
  }
  guard classes > 0 else { raise ShapeError("class count must be positive") }
  let out = allocate_filled(self.layout.shape + [classes], 0.0, dtype~)
  for i in 0..<self.numel() {
    let id = self.data[self.layout.position(i)]
    guard id >= 0 && id < classes else {
      raise IndexError("invalid class index \{id}")
    }
    out.buf.write(i * classes + id, 1.0)
  }
  out
}
