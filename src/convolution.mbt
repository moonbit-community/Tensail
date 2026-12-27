///|
fn add_channel_bias(y : Tensor, bias : Tensor?) -> Tensor raise TensorError {
  match bias {
    None => y
    Some(b) => {
      guard b.rank() == 1 && b.layout.shape[0] == y.layout.shape[1] else {
        raise ShapeError(
          "convolution bias must have one value per output channel",
        )
      }
      y.add(b.reshape([1, b.layout.shape[0], 1, 1]))
    }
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
  guard self.rank() == 4 && weight.rank() == 4 else {
    raise ShapeError("conv2d expects a rank-4 input and weights")
  }
  check_dtype(self, weight)
  let x = self.layout.shape
  let k = weight.layout.shape
  guard groups > 0 &&
    x[1] > 0 &&
    k[0] > 0 &&
    x[1] % groups == 0 &&
    k[0] % groups == 0 &&
    k[1] == x[1] / groups else {
    raise ShapeError("conv2d channels must match the filter groups")
  }
  let (h, w) = windows((x[2], x[3]), (k[2], k[3]), stride, padding, dilation)
  let columns = self.patches(h, w, false)
  let width = columns.layout.shape[1] / groups
  let filters = weight.reshape([groups, k[0] / groups, width])
  let patches = columns.reshape([x[0], groups, width, columns.layout.shape[2]])
  let out = filters.matmul(patches).reshape([x[0], k[0], h.count, w.count])
  add_channel_bias(out, bias)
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
  guard self.rank() == 4 && weight.rank() == 4 else {
    raise ShapeError("conv_transpose2d expects a rank-4 input and weights")
  }
  check_dtype(self, weight)
  let x = self.layout.shape
  let k = weight.layout.shape
  guard groups > 0 && x[1] > 0 && k[1] > 0 && x[1] == k[0] && x[1] % groups == 0 else {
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
    output_padding.0,
  )
  let width = transposed_size(
    x[3],
    k[3],
    stride.1,
    padding.1,
    dilation.1,
    output_padding.1,
  )
  let channels = checked_numel([groups, k[1]])
  ignore(checked_numel([x[0], channels, height, width]))
  let features = product(k[1:])
  let pixels = x[2] * x[3]
  let filters = weight.reshape([groups, x[1] / groups, features]).t()
  let batch = self.reshape([x[0], groups, x[1] / groups, pixels])
  let columns = filters.matmul(batch).reshape([x[0], groups * features, pixels])
  let out = columns.fold2d(
    (height, width),
    (k[2], k[3]),
    stride~,
    padding~,
    dilation~,
  )
  add_channel_bias(out, bias)
}
