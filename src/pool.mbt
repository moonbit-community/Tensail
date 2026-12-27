///|
priv enum Pool {
  Maximum(FixedArray[Int32])
  Average(Bool)
}

///|
/// Padding is at most half the window so every output sees a real cell.
fn Window::bounds(self : Window, out : Int32) -> (Int32, Int32) {
  let begin = out * self.step - self.pad
  (begin.max(0), (begin + self.kernel).min(self.size))
}

///|
/// Forward and transpose use the same clipped rectangle and divisor. The max
/// variant only needs to save one unpadded position per output for backward.
fn[T : Real] pool_kernel(
  values : FixedArray[T],
  offset : Int32,
  length : Int32,
  planes : Int32,
  h : Window,
  w : Window,
  op : Pool,
  backward : Bool,
) -> FixedArray[T] {
  let dest = FixedArray::make(length, T::narrow(0.0))
  if backward && op is Maximum(winners) {
    for i, j in winners {
      dest[j] += values[offset + i]
    }
    return dest
  }
  let mut out = 0
  for plane in 0..<planes {
    let base = plane * h.size * w.size
    for y in 0..<h.count {
      let (top, bottom) = h.bounds(y)
      for x in 0..<w.count {
        let (left, right) = w.bounds(x)
        match op {
          Maximum(positions) => {
            let mut best = base + top * w.size + left
            let mut value = values[offset + best]
            for row in top..<bottom {
              let start = base + row * w.size
              for col in left..<right {
                let next = values[offset + start + col]
                if next > value || next.widen().is_nan() {
                  best = start + col
                  value = next
                }
              }
            }
            dest[out] = value
            if positions.length() != 0 {
              positions[out] = best
            }
          }
          Average(include_pad) => {
            let divisor = if include_pad {
              h.kernel.to_double() * w.kernel.to_double()
            } else {
              ((bottom - top) * (right - left)).to_double()
            }
            if backward {
              let delta = T::narrow(values[offset + out].widen() / divisor)
              for row in top..<bottom {
                let start = base + row * w.size
                for col in left..<right {
                  dest[start + col] += delta
                }
              }
            } else {
              let mut sum = 0.0
              for row in top..<bottom {
                let start = offset + base + row * w.size
                for col in left..<right {
                  sum += values[start + col].widen()
                }
              }
              dest[out] = T::narrow(sum / divisor)
            }
          }
        }
        out += 1
      }
    }
  }
  dest
}

///|
fn pool_apply(
  input : Tensor,
  shape : Array[Int32],
  h : Window,
  w : Window,
  op : Pool,
  backward : Bool,
) -> Tensor {
  let x = input.detach().contiguous()
  let offset = x.layout.offset
  let length = product(shape)
  let planes = shape[0] * shape[1]
  let buf = match x.buf {
    Singles(data) =>
      Singles(pool_kernel(data, offset, length, planes, h, w, op, backward))
    Doubles(data) =>
      Doubles(pool_kernel(data, offset, length, planes, h, w, op, backward))
    Compact(kind, _) =>
      return pool_apply(x.cast(F32), shape, h, w, op, backward).cast(
        kind.dtype(),
      )
  }
  dense(buf, shape)
}

///|
fn Tensor::pool(
  self : Tensor,
  kernel : (Int32, Int32),
  stride : (Int32, Int32)?,
  padding : (Int32, Int32),
  op : Pool,
) -> Tensor raise TensorError {
  let old = self.layout.shape
  guard self.rank() == 4 &&
    padding.0 <= kernel.0 / 2 &&
    padding.1 <= kernel.1 / 2 else {
    raise ShapeError(
      "pooling requires NCHW input and at most half a kernel of padding",
    )
  }
  let (h, w) = windows(
    (old[2], old[3]),
    kernel,
    stride.unwrap_or(kernel),
    padding,
    (1, 1),
  )
  let shape = [old[0], old[1], h.count, w.count]
  let n = checked_numel(shape)
  let op = if self.requires_grad() && op is Maximum(_) {
    Maximum(FixedArray::make(n, 0))
  } else {
    op
  }
  let y = pool_apply(self, shape, h, w, op, false)
  y.with_parent(self, g => pool_apply(g, old, h, w, op, true))
}

///|
/// NCHW max pooling. The first maximum in row-major order receives the
/// gradient. Padded cells cannot win. Stride defaults to the kernel size.
pub fn Tensor::max_pool2d(
  self : Tensor,
  kernel : (Int32, Int32),
  stride? : (Int32, Int32),
  padding~ : (Int32, Int32) = (0, 0),
) -> Tensor raise TensorError {
  self.pool(kernel, stride, padding, Maximum([]))
}

///|
/// NCHW average pooling. Include implicit zero padding in the divisor by
/// default. Set count_include_pad=false to count only real input values.
pub fn Tensor::avg_pool2d(
  self : Tensor,
  kernel : (Int32, Int32),
  stride? : (Int32, Int32),
  padding~ : (Int32, Int32) = (0, 0),
  count_include_pad~ : Bool = true,
) -> Tensor raise TensorError {
  self.pool(kernel, stride, padding, Average(count_include_pad))
}
