///|
/// NCHW grouped convolution. Kernel weights are [out, in/groups, kH, kW].
pub struct Conv2d {
  weight : Parameter
  bias : Parameter?
  priv stride : (Int32, Int32)
  priv padding : (Int32, Int32)
  priv dilation : (Int32, Int32)
  priv groups : Int32
}

///|
/// Initialize each output channel uniformly in ±1/sqrt(fan_in).
pub fn Conv2d::Conv2d(
  in_channels : Int32,
  out_channels : Int32,
  kernel : (Int32, Int32),
  stride~ : (Int32, Int32) = (1, 1),
  padding~ : (Int32, Int32) = (0, 0),
  dilation~ : (Int32, Int32) = (1, 1),
  groups~ : Int32 = 1,
  bias~ : Bool = true,
  dtype~ : DType = F32,
  rng? : @random.Rand,
) -> Conv2d raise TensorError {
  guard groups > 0 &&
    in_channels > 0 &&
    out_channels > 0 &&
    in_channels % groups == 0 &&
    out_channels % groups == 0 else {
    raise @tensail.ShapeError("channels must be positive multiples of groups")
  }
  guard kernel.0 > 0 &&
    kernel.1 > 0 &&
    stride.0 > 0 &&
    stride.1 > 0 &&
    dilation.0 > 0 &&
    dilation.1 > 0 &&
    padding.0 >= 0 &&
    padding.1 >= 0 else {
    raise @tensail.ShapeError("invalid convolution geometry")
  }
  let (weight, bias) = init_affine(
    [out_channels, in_channels / groups, kernel.0, kernel.1],
    bias,
    dtype,
    rng,
  )
  { weight, bias, stride, padding, dilation, groups, }
}

///|
pub impl Module for Conv2d with fn forward(self, x, mode) {
  let bias = self.bias.map(b => b.value(mode~))
  x.conv2d(
    self.weight.value(mode~),
    bias?,
    stride=self.stride,
    padding=self.padding,
    dilation=self.dilation,
    groups=self.groups,
  )
}

///|
pub impl Module for Conv2d with fn parameters(self) {
  match self.bias {
    Some(b) => [self.weight, b]
    None => [self.weight]
  }
}

///|
pub extend Conv2d with Module::{forward, parameters}

///|
/// Non-overlapping pooling layers. The tensor methods also support padding
/// and overlapping windows.
#derive(Debug, Eq)
pub(all) enum Pool2d {
  MaxPool2d((Int32, Int32))
  AvgPool2d((Int32, Int32))
}

///|
pub impl Module for Pool2d with fn forward(self, x, _mode) {
  match self {
    MaxPool2d(kernel) => x.max_pool2d(kernel)
    AvgPool2d(kernel) => x.avg_pool2d(kernel)
  }
}

///|
pub impl Module for Pool2d with fn parameters(_) {
  []
}

///|
pub extend Pool2d with Module::{forward, parameters}
