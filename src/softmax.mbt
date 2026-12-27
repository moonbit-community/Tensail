///|
/// Shift each permitted row prefix before exponentiating. Causal positions
/// beyond the prefix are never read, even if their logits contain NaNs.
fn[T : Real] shift_rows(
  input : FixedArray[T],
  layout : Layout,
  width : Int32,
  kind : Normalization,
) -> FixedArray[T] {
  let { offset, len: n, shape, .. } = layout
  let result = T::unsafe_output(n)
  let src = input.mut_view()
  let dst = result.mut_view()
  for base = 0; base < n; base = base + width {
    let limit = if kind is Causal(diagonal) {
      let q = base / width % shape[shape.length() - 2]
      // Widen before adding an arbitrary signed diagonal.
      (q.to_int64() + diagonal.to_int64() + 1L)
      .max(0L)
      .min(width.to_int64())
      .to_int()
    } else {
      width
    }
    for i in limit..<width {
      dst.unsafe_set(base + i, T::narrow(@double.neg_infinity))
    }
    if limit == 0 {
      continue
    }
    let start = offset + base
    let mut peak = src.unsafe_get(start)
    for i in 1..<limit {
      let v = src.unsafe_get(start + i)
      if v > peak {
        peak = v
      }
    }
    let anchor = T::narrow(finite_anchor(peak.widen()))
    for i in 0..<limit {
      dst.unsafe_set(base + i, src.unsafe_get(start + i) - anchor)
    }
  }
  result
}

///|
/// Both buffers are fresh and local to softmax_rows. Finish in one of them
/// without materializing a tensor of row sums or an additional output.
fn[T : Real] finish_rows(
  shifted : FixedArray[T],
  weights : FixedArray[T],
  width : Int32,
  kind : Normalization,
) -> FixedArray[T] {
  let src = weights.mut_view()
  let logits = shifted.mut_view()
  for base = 0; base < weights.length(); base = base + width {
    let total = sum_span(src, base, width, false, 0.0)
    if kind is LogProbabilities {
      let ln_sum = T::narrow(@math.ln(total))
      for j in base..<(base + width) {
        logits.unsafe_set(j, logits.unsafe_get(j) - ln_sum)
      }
    } else if !(kind is (Masked | Causal(_)) && total == 0.0) {
      let inv = T::narrow(1.0 / total)
      for j in base..<(base + width) {
        src.unsafe_set(j, src.unsafe_get(j) * inv)
      }
    }
  }
  if kind is LogProbabilities {
    shifted
  } else {
    weights
  }
}

///|
fn Tensor::softmax_rows(
  self : Tensor,
  kind : Normalization,
) -> Tensor raise TensorError {
  let shape = self.layout.shape
  let width = shape[shape.length() - 1]
  let shifted = match self.buf {
    Singles(x) => Singles(shift_rows(x, self.layout, width, kind))
    Doubles(x) => Doubles(shift_rows(x, self.layout, width, kind))
    Compact(_, _) =>
      abort("compact logits must be widened before normalization")
  }
  let weights = vec_exp(dense(shifted, shape))
  let output = match (shifted, weights.buf) {
    (Singles(x), Singles(y)) => Singles(finish_rows(x, y, width, kind))
    (Doubles(x), Doubles(y)) => Doubles(finish_rows(x, y, width, kind))
    _ => raise DTypeError("exponential changed precision")
  }
  dense(output, shape)
}
