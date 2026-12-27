///|
/// A Float32 or Float64 tile occupies 8 or 16 KiB, respectively.
const CPU_TILE_ELEMENTS : Int32 = 2048

///|
/// The compiler specializes these kernels once per physical element type.
priv trait Real: Add + Sub + Mul + Div + Compare {
  fn widen(Self) -> Double
  fn narrow(Double) -> Self
  // Every slot must be written before an output is read or published.
  fn unsafe_output(Int32) -> FixedArray[Self]
}

///|
impl Real for Float with fn unsafe_output(n) {
  raw_floats(n)
}

///|
impl Real for Double with fn unsafe_output(n) {
  raw_doubles(n)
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
/// A joint run is a suffix of the common logical shape. An operand with
/// only zero strides before that suffix repeats from the same base, even
/// when the suffix itself is reversed or starts at a nonzero offset.
fn Layout::repeats_block(self : Layout, block : Int32) -> Bool {
  if self.contiguous || self.len <= block {
    return false
  }
  let mut covered = block
  for i, size in self.shape {
    if covered >= self.len {
      break
    }
    if size > 1 && self.strides[i] != 0 {
      return false
    }
    covered *= size
  }
  true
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
  let out = T::unsafe_output(n)
  // Both layouts cover the same logical shape. A joint run stays inside
  // each backing allocation. Only the fresh output view is writable here.
  let lhs = x.mut_view()
  let rhs = y.mut_view()
  let dest = out.mut_view()
  if a.contiguous && b.contiguous {
    zip_span(op, lhs, a.offset, 1, rhs, b.offset, 1, dest, 0, n)
    return out
  }
  let (na, sa) = a.run()
  let (nb, sb) = b.run()
  let block = na.min(nb)
  let fixed_a = a.repeats_block(block)
  let fixed_b = b.repeats_block(block)
  for base = 0; base < n; base = base + block {
    let ax = if fixed_a { a.offset } else { a.position(base) }
    let by = if fixed_b { b.offset } else { b.position(base) }
    zip_span(op, lhs, ax, sa, rhs, by, sb, dest, base, block)
  }
  out
}

///|
/// Each span lies within a single verified layout run. Inputs may alias
/// each other. The destination always has separate storage.
#inline
fn[T : Real] zip_span(
  op : Binary,
  lhs : MutArrayView[T],
  ax : Int32,
  sa : Int32,
  rhs : MutArrayView[T],
  by : Int32,
  sb : Int32,
  dest : MutArrayView[T],
  base : Int32,
  block : Int32,
) -> Unit {
  if sa == 1 && sb == 1 {
    // Select once per run so the native compiler sees straight-line loops.
    match op {
      Plus =>
        for j in 0..<block {
          dest.unsafe_set(
            base + j,
            lhs.unsafe_get(ax + j) + rhs.unsafe_get(by + j),
          )
        }
      Minus =>
        for j in 0..<block {
          dest.unsafe_set(
            base + j,
            lhs.unsafe_get(ax + j) - rhs.unsafe_get(by + j),
          )
        }
      Times =>
        for j in 0..<block {
          dest.unsafe_set(
            base + j,
            lhs.unsafe_get(ax + j) * rhs.unsafe_get(by + j),
          )
        }
      Divide =>
        for j in 0..<block {
          dest.unsafe_set(
            base + j,
            lhs.unsafe_get(ax + j) / rhs.unsafe_get(by + j),
          )
        }
    }
  } else {
    for j in 0..<block {
      dest.unsafe_set(
        base + j,
        binary_value(
          op,
          lhs.unsafe_get(ax + j * sa),
          rhs.unsafe_get(by + j * sb),
        ),
      )
    }
  }
}

///|
fn Tensor::binary(
  self : Tensor,
  other : Tensor,
  op : Binary,
) -> Tensor raise TensorError {
  if recording.val is Some(r) {
    let expr = r.require(self).zip(r.require(other), op)
    return recorded(r.eager(() => self.binary(other, op)), expr)
  }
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
    (Compact(k, x), Compact(l, y)) if k == l =>
      k.generate(a.len, i => {
        binary_value(op, k.unpack(x[a.position(i)]), k.unpack(y[b.position(i)]))
      })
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
#inline
fn[T : Real] map_kernel(
  x : FixedArray[T],
  a : Layout,
  f : (Double) -> Double,
) -> FixedArray[T] {
  let (block, stride) = a.run()
  let out = T::unsafe_output(a.len)
  let input = x.mut_view()
  let dest = out.mut_view()
  for base = 0; base < a.len; base = base + block {
    let src = a.position(base)
    for i in 0..<block {
      dest.unsafe_set(
        base + i,
        T::narrow(f(input.unsafe_get(src + i * stride).widen())),
      )
    }
  }
  out
}

///|
#inline
fn Tensor::map_raw(self : Tensor, f : (Double) -> Double) -> Tensor {
  let buf = match self.buf {
    Singles(x) => Singles(map_kernel(x, self.layout, f))
    Doubles(x) => Doubles(map_kernel(x, self.layout, f))
    Compact(kind, x) =>
      kind.generate(self.numel(), i => {
        f(kind.unpack(x[self.layout.position(i)]))
      })
  }
  dense(buf, self.layout.shape)
}

///|
priv enum ScalarOp {
  Scale(Double)
  Shift(Double)
  Rectify
  Root
  Squared
}

///|
/// Dispatch once per strided run so the compiler can vectorize the loop.
fn[T : Real] scalar_kernel(
  x : FixedArray[T],
  layout : Layout,
  op : ScalarOp,
) -> FixedArray[T] {
  let out = T::unsafe_output(layout.len)
  let src = x.mut_view()
  let dst = out.mut_view()
  let (block, stride) = layout.run()
  for base = 0; base < layout.len; base = base + block {
    let start = layout.position(base)
    scalar_span(op, src, start, stride, dst, base, block)
  }
  out
}

///|
#inline
fn[T : Real] scalar_span(
  op : ScalarOp,
  src : MutArrayView[T],
  start : Int32,
  stride : Int32,
  dst : MutArrayView[T],
  base : Int32,
  block : Int32,
) -> Unit {
  match op {
    Scale(factor) =>
      for i in 0..<block {
        dst.unsafe_set(
          base + i,
          T::narrow(src.unsafe_get(start + i * stride).widen() * factor),
        )
      }
    Shift(delta) =>
      for i in 0..<block {
        dst.unsafe_set(
          base + i,
          T::narrow(src.unsafe_get(start + i * stride).widen() + delta),
        )
      }
    Rectify =>
      for i in 0..<block {
        let v = src.unsafe_get(start + i * stride)
        dst.unsafe_set(
          base + i,
          if v < T::narrow(0.0) {
            T::narrow(0.0)
          } else {
            v
          },
        )
      }
    Root =>
      for i in 0..<block {
        dst.unsafe_set(
          base + i,
          T::narrow(src.unsafe_get(start + i * stride).widen().sqrt()),
        )
      }
    Squared =>
      for i in 0..<block {
        let v = src.unsafe_get(start + i * stride)
        dst.unsafe_set(base + i, v * v)
      }
  }
}

///|
fn Tensor::scalar_op(self : Tensor, op : ScalarOp) -> Tensor {
  let out = match self.buf {
    Singles(x) => Singles(scalar_kernel(x, self.layout, op))
    Doubles(x) => Doubles(scalar_kernel(x, self.layout, op))
    Compact(kind, x) =>
      kind.generate(self.numel(), i => {
        let v = kind.unpack(x[self.layout.position(i)])
        match op {
          Scale(factor) => v * factor
          Shift(delta) => v + delta
          Rectify => if v < 0.0 { 0.0 } else { v }
          Squared => v * v
          Root => v.sqrt()
        }
      })
  }
  dense(out, self.layout.shape)
}

///|
/// Multiply by a scalar.
pub fn Tensor::scale(self : Tensor, factor : Double) -> Tensor {
  self
  .scalar_op(Scale(factor))
  .with_parent(self, g => g.scale(factor))
  .observed(self, x => x.scale(factor))
}

///|
/// Add a scalar.
pub fn Tensor::shift(self : Tensor, delta : Double) -> Tensor {
  self
  .scalar_op(Shift(delta))
  .with_parent(self, g => g)
  .observed(self, x => x.shift(delta))
}

///|
/// Elementwise negation.
pub fn Tensor::neg(self : Tensor) -> Tensor {
  self.scale(-1.0)
}
