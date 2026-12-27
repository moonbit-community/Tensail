///|
/// Scalar coefficients are prepared once per optimizer step.
priv struct AdamCoefficients {
  beta1 : Double
  beta2 : Double
  eps : Double
  rate : Double
  correction : Double
  clip : Double
  l2 : Double
  shrink : Double
}

///|
/// All four spans have the same verified length. Read the old snapshots
/// once, round moments to storage precision, and write three new buffers.
/// No writes to the live optimizer state occur in this kernel.
fn[T : Real] adam_kernel(
  w : MutArrayView[T],
  g : MutArrayView[T],
  m : MutArrayView[T],
  v : MutArrayView[T],
  c : AdamCoefficients,
) -> (FixedArray[T], FixedArray[T], FixedArray[T]) {
  let n = w.length()
  let weights = FixedArray::make(n, T::narrow(0.0))
  let first = FixedArray::make(n, T::narrow(0.0))
  let second = FixedArray::make(n, T::narrow(0.0))
  let dst = weights.mut_view()
  let means = first.mut_view()
  let variances = second.mut_view()
  for i in 0..<n {
    let old = w.unsafe_get(i).widen()
    let grad = g.unsafe_get(i).widen() * c.clip + old * c.l2
    let mean = T::narrow(
      m.unsafe_get(i).widen() * c.beta1 + grad * (1.0 - c.beta1),
    )
    let variance = T::narrow(
      v.unsafe_get(i).widen() * c.beta2 + grad * (1.0 - c.beta2) * grad,
    )
    means.unsafe_set(i, mean)
    variances.unsafe_set(i, variance)
    let denom = variance.widen().sqrt() * c.correction + c.eps
    let update = mean.widen() / denom * c.rate
    dst.unsafe_set(i, T::narrow(old * c.shrink - update))
  }
  (weights, first, second)
}

///|
fn[T] adam_span(data : FixedArray[T], layout : Layout) -> MutArrayView[T] {
  data.mut_view(start=layout.offset, end=layout.offset + layout.len)
}

///|
/// Internal functional Adam primitive. Optimizer state validation and
/// commits belong to the optim package. No mutable storage crosses packages.
#internal(optim, "Use the optim package for Adam or AdamW")
pub fn adam_update(
  weight : Tensor,
  gradient : Tensor,
  first : Tensor,
  second : Tensor,
  beta1~ : Double,
  beta2~ : Double,
  eps~ : Double,
  rate~ : Double,
  correction~ : Double,
  clip~ : Double,
  l2~ : Double,
  shrink~ : Double,
) -> (Tensor, Tensor, Tensor) raise TensorError {
  let shape = weight.layout.shape
  guard shape == gradient.layout.shape &&
    shape == first.layout.shape &&
    shape == second.layout.shape else {
    raise ShapeError("Adam inputs must have equal shapes")
  }
  let w = weight.detach().contiguous()
  let g = gradient.detach().contiguous()
  let m = first.detach().contiguous()
  let v = second.detach().contiguous()
  let c = { beta1, beta2, eps, rate, correction, clip, l2, shrink, }
  match (w.buf, g.buf, m.buf, v.buf) {
    (Singles(x), Singles(y), Singles(u), Singles(z)) => {
      let (weight, mean, variance) = adam_kernel(
        adam_span(x, w.layout),
        adam_span(y, g.layout),
        adam_span(u, m.layout),
        adam_span(z, v.layout),
        c,
      )
      (
        dense(Singles(weight), shape),
        dense(Singles(mean), shape),
        dense(Singles(variance), shape),
      )
    }
    (Doubles(x), Doubles(y), Doubles(u), Doubles(z)) => {
      let (weight, mean, variance) = adam_kernel(
        adam_span(x, w.layout),
        adam_span(y, g.layout),
        adam_span(u, m.layout),
        adam_span(z, v.layout),
        c,
      )
      (
        dense(Doubles(weight), shape),
        dense(Doubles(mean), shape),
        dense(Doubles(variance), shape),
      )
    }
    _ => raise DTypeError("Adam inputs must have equal precision")
  }
}
