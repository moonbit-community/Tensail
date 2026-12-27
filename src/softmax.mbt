///|
/// Shift independent rows. Invalid logits still flow to the exponential, so
/// any NaN propagates to its whole row. Infinite anchors are handled by the
/// same rule as in logsumexp.
fn[T : Real] shift_rows(
  input : FixedArray[T],
  offset : Int32,
  n : Int32,
  width : Int32,
) -> FixedArray[T] {
  let result = T::unsafe_output(n)
  let src = input.mut_view()
  let dst = result.mut_view()
  for base = 0; base < n; base = base + width {
    let start = offset + base
    let mut peak = src.unsafe_get(start)
    for i in 1..<width {
      let v = src.unsafe_get(start + i)
      if v > peak {
        peak = v
      }
    }
    let anchor = T::narrow(finite_anchor(peak.widen()))
    for i in 0..<width {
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
    } else if !(kind is Masked && total == 0.0) {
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
  width : Int32,
  kind : Normalization,
) -> Tensor raise TensorError {
  let n = self.numel()
  let offset = self.layout.offset
  let shape = self.layout.shape
  let shifted = match self.buf {
    Singles(x) => Singles(shift_rows(x, offset, n, width))
    Doubles(x) => Doubles(shift_rows(x, offset, n, width))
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
