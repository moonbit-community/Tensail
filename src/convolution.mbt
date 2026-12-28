///|
/// The same geometry describes three contractions over image pixels,
/// filters and output pixels. Transposed convolution computes the image.
priv enum ConvResult {
  Features
  Image
  Filters
}

///|
priv struct Conv2d {
  image : Array[Int32]
  filters : Array[Int32]
  features : Array[Int32]
  h : Window
  w : Window
  groups : Int32
}

///|
fn Conv2d::shape(self : Conv2d, result : ConvResult) -> Array[Int32] {
  match result {
    Image => self.image
    Filters => self.filters
    Features => self.features
  }
}

///|
fn convolution(
  x : Array[Int32],
  k : Array[Int32],
  stride : (Int32, Int32),
  padding : (Int32, Int32),
  dilation : (Int32, Int32),
  groups : Int32,
  extra? : (Int32, Int32),
) -> Conv2d raise TensorError {
  guard x.length() == 4 && k.length() == 4 else {
    raise ShapeError("2D convolution expects a rank-4 input and weights")
  }
  guard groups > 0 && k[0] > 0 && k[0] % groups == 0 && k[1] > 0 else {
    raise ShapeError("convolution channels must match the filter groups")
  }
  let channels = checked_numel([groups, k[1]])
  let image = if extra is Some((dh, dw)) {
    guard x[1] == k[0] else {
      raise ShapeError(
        "transposed convolution channels must match the filter groups",
      )
    }
    let height = transposed_size(
      x[2],
      k[2],
      stride.0,
      padding.0,
      dilation.0,
      dh,
    )
    let width = transposed_size(x[3], k[3], stride.1, padding.1, dilation.1, dw)
    [x[0], channels, height, width]
  } else {
    guard x[1] == channels else {
      raise ShapeError("conv2d channels must match the filter groups")
    }
    x
  }
  let (h, w) = windows(
    (image[2], image[3]),
    (k[2], k[3]),
    stride,
    padding,
    dilation,
  )
  let features = [x[0], k[0], h.count, w.count]
  ignore(checked_numel(image))
  ignore(checked_numel(features))
  { image, filters: k, features, h, w, groups, }
}

///|
fn Conv2d::bias_shape(
  self : Conv2d,
  result : ConvResult,
  bias : Array[Int32],
) -> Array[Int32] raise TensorError {
  guard bias.length() == 1 && bias[0] == self.shape(result)[1] else {
    raise ShapeError("convolution bias must have one value per output channel")
  }
  [1, bias[0], 1, 1]
}

///|
/// The portable path uses existing differentiable window and matrix kernels.
/// Only it needs the expanded column shape to fit the host element limit.
fn Conv2d::eval(
  self : Conv2d,
  result : ConvResult,
  a : Tensor,
  b : Tensor,
) -> Tensor raise TensorError {
  let n = self.image[0]
  let g = self.groups
  let outputs = self.filters[0] / g
  let width = product(self.filters[1:])
  let pixels = self.h.count * self.w.count
  let patches = [n, g, width, pixels]
  let features = [n, g, outputs, pixels]
  let filters = [g, outputs, width]
  match result {
    Features => {
      let cols = a.patches(self.h, self.w, false).reshape(patches)
      b.reshape(filters).matmul(cols).reshape(self.features)
    }
    Image => {
      let cols = b.reshape(filters).t().matmul(a.reshape(features))
      cols.reshape([n, g * width, pixels]).patches(self.h, self.w, true)
    }
    Filters => {
      let cols = a.patches(self.h, self.w, false).reshape(patches)
      b.reshape(features).matmul(cols.t()).sum(axis=0).reshape(self.filters)
    }
  }
}

///|
fn Conv2d::apply(
  self : Conv2d,
  result : ConvResult,
  x : Tensor,
  weight : Tensor,
  bias : Tensor?,
) -> Tensor raise TensorError {
  check_dtype(x, weight)
  let y = if recording.val is Some(r) {
    let expr = self.record(result, r.require(x), r.require(weight))
    r.placeholder(expr)
  } else {
    self.eval(result, x, weight)
  }
  match bias {
    None => y
    Some(b) => y.add(b.reshape(self.bias_shape(result, b.layout.shape)))
  }
}

///|
/// Cross-correlation on NCHW input with weights [out, in/groups, kH, kW].
/// The two tuple components are vertical and horizontal respectively.
pub fn Tensor::conv2d(
  self : Tensor,
  weight : Tensor,
  bias? : Tensor,
  stride~ : (Int32, Int32) = (1, 1),
  padding~ : (Int32, Int32) = (0, 0),
  dilation~ : (Int32, Int32) = (1, 1),
  groups~ : Int32 = 1,
) -> Tensor raise TensorError {
  let spec = convolution(
    self.layout.shape,
    weight.layout.shape,
    stride,
    padding,
    dilation,
    groups,
  )
  spec.apply(Features, self, weight, bias)
}

///|
fn transposed_size(
  n : Int32,
  kernel : Int32,
  step : Int32,
  padding : Int32,
  dilation : Int32,
  extra : Int32,
) -> Int32 raise TensorError {
  guard n > 0 &&
    kernel > 0 &&
    step > 0 &&
    padding >= 0 &&
    dilation > 0 &&
    extra >= 0 &&
    extra < step else {
    raise ShapeError(
      "invalid transposed convolution dimensions or output padding",
    )
  }
  let size = (n - 1).to_int64() * step.to_int64() -
    2L * padding.to_int64() +
    (kernel - 1).to_int64() * dilation.to_int64() +
    extra.to_int64() +
    1L
  guard size > 0L && size <= @int.MAX_VALUE.to_int64() else {
    raise ShapeError("transposed convolution output size is invalid")
  }
  size.to_int()
}

///|
/// Adjoint of conv2d with weights [in, out/groups, kH, kW]. Output padding
/// selects the spatial size when stride is greater than one.
pub fn Tensor::conv_transpose2d(
  self : Tensor,
  weight : Tensor,
  bias? : Tensor,
  stride~ : (Int32, Int32) = (1, 1),
  padding~ : (Int32, Int32) = (0, 0),
  output_padding~ : (Int32, Int32) = (0, 0),
  dilation~ : (Int32, Int32) = (1, 1),
  groups~ : Int32 = 1,
) -> Tensor raise TensorError {
  let spec = convolution(
    self.layout.shape,
    weight.layout.shape,
    stride,
    padding,
    dilation,
    groups,
    extra=output_padding,
  )
  spec.apply(Image, self, weight, bias)
}
