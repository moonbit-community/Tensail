///|
/// Initialize in logical row-major order. No intermediate input array is needed.
pub fn generate(
  shape : ArrayView[Int32],
  init : (Int32) -> Double,
  dtype~ : DType = F32,
  requires_grad~ : Bool = false,
) -> Tensor raise TensorError {
  let n = checked_numel(shape)
  let dims = shape.to_owned()
  let buf = match dtype {
    F32 => Singles(FixedArray::makei(n, i => Float::from_double(init(i))))
    F64 => Doubles(FixedArray::makei(n, init))
    F16 | BF16 => packed_format(dtype).generate(n, init)
  }
  dense(buf, dims, requires_grad~)
}

///|
/// The half-open integer range [start, end), stored in the requested precision.
pub fn arange(
  end : Int32,
  start~ : Int32 = 0,
  step~ : Int32 = 1,
  dtype~ : DType = F32,
  requires_grad~ : Bool = false,
) -> Tensor raise TensorError {
  guard step != 0 else { raise InvalidArgument("arange step must be nonzero") }
  let distance = end.to_int64() - start.to_int64()
  let delta = step.to_int64()
  let n = if distance == 0L || (distance < 0L) != (step < 0) {
    0L
  } else {
    1L + (distance.abs() - 1L) / delta.abs()
  }
  guard n <= @int.MAX_VALUE.to_int64() else {
    raise ShapeError("range is too large")
  }
  generate(
    [n.to_int()],
    i => (start.to_int64() + i.to_int64() * delta).to_double(),
    dtype~,
    requires_grad~,
  )
}

///|
/// Equally spaced points including both endpoints when steps exceeds one.
pub fn linspace(
  start : Double,
  end : Double,
  steps : Int32,
  dtype~ : DType = F32,
  requires_grad~ : Bool = false,
) -> Tensor raise TensorError {
  generate(
    [steps],
    i => {
      if i == 0 {
        start
      } else if i == steps - 1 {
        end
      } else {
        let t = i.to_double() / (steps - 1).to_double()
        (1.0 - t) * start + t * end
      }
    },
    dtype~,
    requires_grad~,
  )
}

///|
/// Reproducible PCG stream. Share it across calls to advance the same sequence.
pub fn generator(seed : UInt64) -> @random.Rand {
  @random.Rand::pcg(0UL, seed)
}

///|
fn uniform(rng : @random.Rand?) -> Double {
  match rng {
    Some(r) => r.double()
    None => @random.double()
  }
}

///|
/// Independent uniform samples from [low, high), rounded to storage precision.
pub fn rand(
  shape : ArrayView[Int32],
  low~ : Double = 0.0,
  high~ : Double = 1.0,
  rng? : @random.Rand,
  dtype~ : DType = F32,
  requires_grad~ : Bool = false,
) -> Tensor raise TensorError {
  capture_forbidden("random input must be supplied as a tensor")
  let width = high - low
  guard width.is_finite() && width > 0.0 else {
    raise InvalidArgument("uniform range must have positive finite width")
  }
  generate(shape, _ => low + width * uniform(rng), dtype~, requires_grad~)
}

///|
/// Normal samples. The Box-Muller transform uses both values of each pair.
pub fn randn(
  shape : ArrayView[Int32],
  mean~ : Double = 0.0,
  std~ : Double = 1.0,
  rng? : @random.Rand,
  dtype~ : DType = F32,
  requires_grad~ : Bool = false,
) -> Tensor raise TensorError {
  capture_forbidden("random input must be supplied as a tensor")
  guard mean.is_finite() && std.is_finite() && std >= 0.0 else {
    raise InvalidArgument(
      "expected a finite mean and nonnegative finite standard deviation",
    )
  }
  let out = allocate_filled(shape, 0.0, dtype~, requires_grad~)
  let n = out.numel()
  for i = 0; i < n; i = i + 2 {
    let r = (-2.0 * @math.ln(1.0 - uniform(rng))).sqrt() * std
    let theta = 2.0 * @math.PI * uniform(rng)
    out.buf.write(i, mean + r * @math.cos(theta))
    if i + 1 < n {
      out.buf.write(i + 1, mean + r * @math.sin(theta))
    }
  }
  out
}
