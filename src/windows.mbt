///|
/// One spatial axis of a sliding window. A checked padded span bounds the
/// products used to address each sample in the kernel.
priv struct Window {
  size : Int32
  kernel : Int32
  step : Int32
  pad : Int32
  dilation : Int32
  count : Int32
}

///|
fn window(
  size : Int32,
  kernel : Int32,
  step : Int32,
  pad : Int32,
  dilation : Int32,
) -> Window raise TensorError {
  guard size > 0 && kernel > 0 && step > 0 && pad >= 0 && dilation > 0 else {
    raise ShapeError(
      "expected positive spatial, kernel, stride and dilation sizes and nonnegative padding",
    )
  }
  let extent = (kernel - 1).to_int64() * dilation.to_int64() + 1L
  let padded = size.to_int64() + 2L * pad.to_int64()
  guard extent <= padded && padded <= @int.MAX_VALUE.to_int64() else {
    raise ShapeError(
      "kernel exceeds padded input or spatial extent is too large",
    )
  }
  let count = (padded - extent).to_int() / step + 1
  { size, kernel, step, pad, dilation, count, }
}

///|
fn windows(
  size : (Int32, Int32),
  kernel : (Int32, Int32),
  stride : (Int32, Int32),
  padding : (Int32, Int32),
  dilation : (Int32, Int32),
) -> (Window, Window) raise TensorError {
  (
    window(size.0, kernel.0, stride.0, padding.0, dilation.0),
    window(size.1, kernel.1, stride.1, padding.1, dilation.1),
  )
}

///|
/// Unfold and its adjoint traverse identical coordinates. Columns are laid
/// out as [batch, channel * kernel_height * kernel_width, output_pixels].
fn[T : Real] patch_kernel(
  source : FixedArray[T],
  offset : Int32,
  length : Int32,
  planes : Int32,
  h : Window,
  w : Window,
  fold : Bool,
) -> FixedArray[T] {
  let result = FixedArray::make(length, T::narrow(0.0))
  for plane in 0..<planes {
    let image = plane * h.size * w.size
    for ky in 0..<h.kernel {
      let top = ky * h.dilation - h.pad
      for kx in 0..<w.kernel {
        let left = kx * w.dilation - w.pad
        let column = ((plane * h.kernel + ky) * w.kernel + kx) *
          h.count *
          w.count
        // Horizontal bounds are constant across all output rows of a tap.
        let begin = if left < 0 { 1 + (-left - 1) / w.step } else { 0 }
        let end = if left >= w.size {
          0
        } else {
          (1 + (w.size - left - 1) / w.step).min(w.count)
        }
        if begin >= end {
          continue
        }
        for y in 0..<h.count {
          let iy = top + y * h.step
          if iy < 0 || iy >= h.size {
            continue
          }
          let row = image + iy * w.size + left
          let col = column + y * w.count
          if fold {
            for x in begin..<end {
              result[row + x * w.step] += source[offset + col + x]
            }
          } else if w.step == 1 {
            source.blit_to(
              result,
              src_offset=offset + row + begin,
              dst_offset=col + begin,
              len=end - begin,
            )
          } else {
            for x in begin..<end {
              result[col + x] = source[offset + row + x * w.step]
            }
          }
        }
      }
    }
  }
  result
}

///|
fn patch_shape(
  dims : Array[Int32],
  h : Window,
  w : Window,
  fold : Bool,
) -> Array[Int32] raise TensorError {
  let area = checked_numel([h.kernel, w.kernel])
  let pixels = checked_numel([h.count, w.count])
  let channels = if fold {
    guard dims[1] % area == 0 && dims[2] == pixels else {
      raise ShapeError("incompatible patch count or channel count")
    }
    dims[1] / area
  } else {
    dims[1]
  }
  let n = dims[0]
  let packed = checked_numel([channels, area])
  let shape = if fold {
    [n, channels, h.size, w.size]
  } else {
    [n, packed, pixels]
  }
  ignore(checked_numel(shape))
  shape
}

///|
fn Window::pointwise(self : Window) -> Bool {
  self.kernel == 1 && self.step == 1 && self.pad == 0
}

///|
fn Tensor::patches(
  self : Tensor,
  h : Window,
  w : Window,
  fold : Bool,
) -> Tensor raise TensorError {
  let shape = patch_shape(self.layout.shape, h, w, fold)
  if h.pointwise() && w.pointwise() {
    return self.reshape(shape)
  }
  if recording.val is Some(r) {
    let expr = r.graph.record(Patches(h, w, fold), [r.require(self).id], shape)
    return r.placeholder(expr)
  }
  let length = product(shape)
  let x = self.contiguous()
  let planes = shape[0] * (if fold { shape[1] } else { self.layout.shape[1] })
  let offset = x.layout.offset
  let out = match x.buf {
    Singles(data) =>
      Singles(patch_kernel(data, offset, length, planes, h, w, fold))
    Doubles(data) =>
      Doubles(patch_kernel(data, offset, length, planes, h, w, fold))
    Compact(kind, _) =>
      return self.cast(F32).patches(h, w, fold).cast(kind.dtype())
  }
  dense(out, shape).with_parent(self, g => g.patches(h, w, !fold))
}

///|
/// Extract zero-padded NCHW sliding windows into [N, C*kH*kW, outH*outW].
pub fn Tensor::unfold2d(
  self : Tensor,
  kernel : (Int32, Int32),
  stride~ : (Int32, Int32) = (1, 1),
  padding~ : (Int32, Int32) = (0, 0),
  dilation~ : (Int32, Int32) = (1, 1),
) -> Tensor raise TensorError {
  guard self.rank() == 4 else {
    raise ShapeError("unfold2d expects NCHW input")
  }
  let (h, w) = windows(
    (self.layout.shape[2], self.layout.shape[3]),
    kernel,
    stride,
    padding,
    dilation,
  )
  self.patches(h, w, false)
}

///|
/// Sum contributions from overlapping window columns back into an NCHW image.
pub fn Tensor::fold2d(
  self : Tensor,
  output_size : (Int32, Int32),
  kernel : (Int32, Int32),
  stride~ : (Int32, Int32) = (1, 1),
  padding~ : (Int32, Int32) = (0, 0),
  dilation~ : (Int32, Int32) = (1, 1),
) -> Tensor raise TensorError {
  guard self.rank() == 3 else {
    raise ShapeError("fold2d expects [batch, features, patches]")
  }
  let (h, w) = windows(output_size, kernel, stride, padding, dilation)
  self.patches(h, w, true)
}
