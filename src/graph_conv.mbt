///|
fn Conv2d::record(
  self : Conv2d,
  result : ConvResult,
  a : Expr,
  b : Expr,
) -> Expr raise TensorError {
  a.graph.check_owner(b)
  a.graph.record(Convolve(self, result), [a.id, b.id], self.shape(result))
}

///|
fn Conv2d::with_bias(
  self : Conv2d,
  result : ConvResult,
  x : Expr,
  weight : Expr,
  bias : Expr?,
) -> Expr raise TensorError {
  let y = self.record(result, x, weight)
  match bias {
    None => y
    Some(b) => {
      x.graph.check_owner(b)
      y.add(b.reshape(self.bias_shape(result, b.dims())))
    }
  }
}

///|
/// Grouped NCHW cross-correlation with [out, in/groups, kH, kW] filters.
pub fn Expr::conv2d(
  self : Expr,
  weight : Expr,
  bias? : Expr,
  stride~ : (Int32, Int32) = (1, 1),
  padding~ : (Int32, Int32) = (0, 0),
  dilation~ : (Int32, Int32) = (1, 1),
  groups~ : Int32 = 1,
) -> Expr raise TensorError {
  let spec = convolution(
    self.dims(),
    weight.dims(),
    stride,
    padding,
    dilation,
    groups,
  )
  spec.with_bias(Features, self, weight, bias)
}

///|
/// Adjoint convolution. Output padding disambiguates the original image size.
pub fn Expr::conv_transpose2d(
  self : Expr,
  weight : Expr,
  bias? : Expr,
  stride~ : (Int32, Int32) = (1, 1),
  padding~ : (Int32, Int32) = (0, 0),
  output_padding~ : (Int32, Int32) = (0, 0),
  dilation~ : (Int32, Int32) = (1, 1),
  groups~ : Int32 = 1,
) -> Expr raise TensorError {
  let spec = convolution(
    self.dims(),
    weight.dims(),
    stride,
    padding,
    dilation,
    groups,
    extra=output_padding,
  )
  spec.with_bias(Image, self, weight, bias)
}

///|
/// Rotate the three arguments of the same bilinear pairing. Input ordering
/// is (image, filters), (features, filters), or (image, features).
fn Conv2d::pullback(
  self : Conv2d,
  result : ConvResult,
  a : Expr,
  b : Expr,
  index : Int32,
  g : Expr,
) -> Expr raise TensorError {
  match (result, index) {
    (Features, 0) => self.record(Image, g, b)
    (Features, _) => self.record(Filters, a, g)
    (Image, 0) => self.record(Features, g, b)
    (Image, _) => self.record(Filters, g, a)
    (Filters, 0) => self.record(Image, b, g)
    (Filters, _) => self.record(Features, a, g)
  }
}

///|
fn Expr::patches(
  self : Expr,
  h : Window,
  w : Window,
  fold : Bool,
) -> Expr raise TensorError {
  let shape = patch_shape(self.dims(), h, w, fold)
  if h.pointwise() && w.pointwise() {
    return self.reshape(shape)
  }
  self.graph.record(Patches(h, w, fold), [self.id], shape)
}

///|
/// Extract zero-padded NCHW columns for an explicit window operation.
pub fn Expr::unfold2d(
  self : Expr,
  kernel : (Int32, Int32),
  stride~ : (Int32, Int32) = (1, 1),
  padding~ : (Int32, Int32) = (0, 0),
  dilation~ : (Int32, Int32) = (1, 1),
) -> Expr raise TensorError {
  guard self.dims().length() == 4 else {
    raise ShapeError("unfold2d expects NCHW input")
  }
  let (h, w) = windows(
    (self.dims()[2], self.dims()[3]),
    kernel,
    stride,
    padding,
    dilation,
  )
  self.patches(h, w, false)
}

///|
/// Accumulate overlapping columns into an NCHW image.
pub fn Expr::fold2d(
  self : Expr,
  output_size : (Int32, Int32),
  kernel : (Int32, Int32),
  stride~ : (Int32, Int32) = (1, 1),
  padding~ : (Int32, Int32) = (0, 0),
  dilation~ : (Int32, Int32) = (1, 1),
) -> Expr raise TensorError {
  guard self.dims().length() == 3 else {
    raise ShapeError("fold2d expects [batch, features, patches]")
  }
  let (h, w) = windows(output_size, kernel, stride, padding, dilation)
  self.patches(h, w, true)
}

///|
/// NCHW maximum pooling, selecting the first real maximum on ties.
pub fn Expr::max_pool2d(
  self : Expr,
  kernel : (Int32, Int32),
  stride? : (Int32, Int32),
  padding~ : (Int32, Int32) = (0, 0),
) -> Expr raise TensorError {
  let (h, w, shape) = pool_windows(self.dims(), kernel, stride, padding)
  self.graph.record(Pooling(h, w, Maximum), [self.id], shape)
}

///|
/// NCHW average pooling with an optional clipped divisor.
pub fn Expr::avg_pool2d(
  self : Expr,
  kernel : (Int32, Int32),
  stride? : (Int32, Int32),
  padding~ : (Int32, Int32) = (0, 0),
  count_include_pad~ : Bool = true,
) -> Expr raise TensorError {
  let (h, w, shape) = pool_windows(self.dims(), kernel, stride, padding)
  self.graph.record(Pooling(h, w, Average(count_include_pad)), [self.id], shape)
}
