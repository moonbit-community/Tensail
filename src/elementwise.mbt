///|
/// The compiler specializes these kernels once per physical element type.
priv trait Real: Add + Sub + Mul + Div + Compare {
  fn widen(Self) -> Double
  fn narrow(Double) -> Self
}

///|
impl Real for Float with fn widen(x) {
  x.to_double()
}

///|
impl Real for Double with fn widen(x) {
  x
}

///|
impl Real for Float with fn narrow(x) {
  Float::from_double(x)
}

///|
impl Real for Double with fn narrow(x) {
  x
}

///|
priv enum Binary {
  Plus
  Minus
  Times
  Divide
}

///|
#inline
fn[T : Real] binary_value(op : Binary, a : T, b : T) -> T {
  match op {
    Plus => a + b
    Minus => a - b
    Times => a * b
    Divide => a / b
  }
}

///|
fn[T : Real] zip_kernel(
  op : Binary,
  x : FixedArray[T],
  a : Layout,
  y : FixedArray[T],
  b : Layout,
) -> FixedArray[T] {
  let n = a.len
  if a.contiguous && b.contiguous {
    let ao = a.offset
    let bo = b.offset
    return FixedArray::makei(n, i => binary_value(op, x[ao + i], y[bo + i]))
  }
  let (na, sa) = a.run()
  let (nb, sb) = b.run()
  let block = na.min(nb)
  let out = FixedArray::make(n, T::narrow(0.0))
  for base = 0; base < n; base = base + block {
    let ax = a.position(base)
    let by = b.position(base)
    for j in 0..<block {
      out[base + j] = binary_value(op, x[ax + j * sa], y[by + j * sb])
    }
  }
  out
}

///|
fn Tensor::binary(
  self : Tensor,
  other : Tensor,
  op : Binary,
) -> Tensor raise TensorError {
  check_dtype(self, other)
  let shape = if self.layout.shape == other.layout.shape {
    self.layout.shape
  } else {
    broadcast_shape(self.layout.shape, other.layout.shape)
  }
  let a = self.layout.expand(shape)
  let b = other.layout.expand(shape)
  let buf = match (self.buf, other.buf) {
    (Singles(x), Singles(y)) => Singles(zip_kernel(op, x, a, y, b))
    (Doubles(x), Doubles(y)) => Doubles(zip_kernel(op, x, a, y, b))
    _ => raise DTypeError("binary operation requires matching dtypes")
  }
  let result = dense(buf, shape)
  if !self.requires_grad() && !other.requires_grad() {
    return result
  }
  let edges : Array[Edge] = []
  if self.node is Some(parent) {
    let target = self.layout.shape
    let pullback : (Tensor) -> Tensor raise TensorError = match op {
      Plus | Minus => g => g.sum_to(target)
      Times => {
        let rhs = other.detach()
        g => g.mul(rhs).sum_to(target)
      }
      Divide => {
        let rhs = other.detach()
        g => g.div(rhs).sum_to(target)
      }
    }
    edges.push({ parent, pullback, })
  }
  if other.node is Some(parent) {
    let target = other.layout.shape
    let pullback : (Tensor) -> Tensor raise TensorError = match op {
      Plus => g => g.sum_to(target)
      Minus => g => g.sum_to(target).neg()
      Times => {
        let lhs = self.detach()
        g => g.mul(lhs).sum_to(target)
      }
      Divide => {
        let rhs = other.detach()
        g => g.mul(result).div(rhs).neg().sum_to(target)
      }
    }
    edges.push({ parent, pullback, })
  }
  result.with_edges(edges)
}

///|
/// Elementwise addition with trailing-axis broadcasting.
pub fn Tensor::add(self : Tensor, other : Tensor) -> Tensor raise TensorError {
  self.binary(other, Plus)
}

///|
/// Elementwise subtraction with broadcasting.
pub fn Tensor::sub(self : Tensor, other : Tensor) -> Tensor raise TensorError {
  self.binary(other, Minus)
}

///|
/// Elementwise multiplication with broadcasting.
pub fn Tensor::mul(self : Tensor, other : Tensor) -> Tensor raise TensorError {
  self.binary(other, Times)
}

///|
/// Elementwise IEEE division with broadcasting.
pub fn Tensor::div(self : Tensor, other : Tensor) -> Tensor raise TensorError {
  self.binary(other, Divide)
}

///|
fn[T : Real] map_kernel(
  x : FixedArray[T],
  a : Layout,
  f : (Double) -> Double,
) -> FixedArray[T] {
  if a.contiguous {
    return FixedArray::makei(a.len, i => T::narrow(f(x[a.offset + i].widen())))
  }
  let (block, stride) = a.run()
  let out = FixedArray::make(a.len, T::narrow(0.0))
  for base = 0; base < a.len; base = base + block {
    let src = a.position(base)
    for i in 0..<block {
      out[base + i] = T::narrow(f(x[src + i * stride].widen()))
    }
  }
  out
}

///|
fn Tensor::map_raw(self : Tensor, f : (Double) -> Double) -> Tensor {
  let buf = match self.buf {
    Singles(x) => Singles(map_kernel(x, self.layout, f))
    Doubles(x) => Doubles(map_kernel(x, self.layout, f))
  }
  dense(buf, self.layout.shape)
}

///|
/// Multiply by a scalar.
pub fn Tensor::scale(self : Tensor, factor : Double) -> Tensor {
  self.map_raw(x => x * factor).with_parent(self, g => g.scale(factor))
}

///|
/// Add a scalar.
pub fn Tensor::shift(self : Tensor, delta : Double) -> Tensor {
  self.map_raw(x => x + delta).with_parent(self, g => g)
}

///|
/// Elementwise negation.
pub fn Tensor::neg(self : Tensor) -> Tensor {
  self.scale(-1.0)
}
