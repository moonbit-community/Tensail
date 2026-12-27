///|
/// Nondifferentiable boolean tensor. Comparisons and masks never own graph nodes.
struct Mask {
  data : FixedArray[Bool]
  layout : Layout
}

///|
/// Copy a row-major list of booleans.
pub fn mask(
  data : ArrayView[Bool],
  shape : ArrayView[Int32],
) -> Mask raise TensorError {
  check_length(data.length(), shape)
  {
    data: FixedArray::from_array(data),
    layout: Layout::dense(shape.to_owned()),
  }
}

///|
/// A copy of the mask dimensions.
pub fn Mask::shape(self : Mask) -> Array[Int32] {
  self.layout.shape.copy()
}

///|
/// Export in logical order.
pub fn Mask::to_array(self : Mask) -> Array[Bool] {
  capture_barrier("host read during capture (to_array)")
  Array::makei(self.layout.len, i => self.data[self.layout.position(i)])
}

///|
/// Test if all elements are true. True for an empty mask.
pub fn Mask::all(self : Mask) -> Bool {
  capture_barrier("host read during capture (all)")
  self.layout.len == 0 || self.data.all(x => x)
}

///|
/// Test if any element is true.
pub fn Mask::any(self : Mask) -> Bool {
  capture_barrier("host read during capture (any)")
  self.layout.len != 0 && self.data.any(x => x)
}

///|
/// Count true logical positions, including broadcast repetitions.
pub fn Mask::count(self : Mask) -> Int32 {
  capture_barrier("host read during capture (count)")
  let mut result = 0
  for i in 0..<self.layout.len {
    if self.data[self.layout.position(i)] {
      result += 1
    }
  }
  result
}

///|
/// Logical negation.
pub fn Mask::invert(self : Mask) -> Mask {
  { ..self, data: self.data.map(x => !x), }
}

///|
/// Expand singleton axes as a view.
pub fn Mask::broadcast_to(
  self : Mask,
  shape : ArrayView[Int32],
) -> Mask raise TensorError {
  ignore(checked_numel(shape))
  { ..self, layout: self.layout.expand(shape.to_owned()), }
}

///|
/// Convert false and true to zero and one.
pub fn Mask::to_tensor(self : Mask, dtype~ : DType = F32) -> Tensor {
  let buf = Buffer::filled(self.layout.len, 0.0, dtype)
  for i in 0..<self.layout.len {
    if self.data[self.layout.position(i)] {
      buf.write(i, 1.0)
    }
  }
  dense(buf, self.layout.shape)
}

///|
fn Mask::combine(
  self : Mask,
  other : Mask,
  conjunction : Bool,
) -> Mask raise TensorError {
  let shape = broadcast_shape(self.layout.shape, other.layout.shape)
  let a = self.layout.expand(shape)
  let b = other.layout.expand(shape)
  let data = FixedArray::makei(a.len, i => {
    let x = self.data[a.position(i)]
    let y = other.data[b.position(i)]
    if conjunction {
      x && y
    } else {
      x || y
    }
  })
  { data, layout: Layout::dense(shape), }
}

///|
/// Elementwise logical conjunction.
pub fn Mask::logical_and(self : Mask, other : Mask) -> Mask raise TensorError {
  self.combine(other, true)
}

///|
/// Elementwise logical disjunction.
pub fn Mask::logical_or(self : Mask, other : Mask) -> Mask raise TensorError {
  self.combine(other, false)
}

///|
fn compare_elements(
  x : Tensor,
  y : Tensor,
  op : (Double, Double) -> Bool,
) -> Mask raise TensorError {
  check_dtype(x, y)
  let shape = broadcast_shape(x.layout.shape, y.layout.shape)
  let a = x.layout.expand(shape)
  let b = y.layout.expand(shape)
  let data = FixedArray::makei(a.len, i => {
    op(x.buf.read(a.position(i)), y.buf.read(b.position(i)))
  })
  { data, layout: Layout::dense(shape), }
}

///|
/// Elementwise equality with broadcasting.
pub fn Tensor::eq(self : Tensor, other : Tensor) -> Mask raise TensorError {
  compare_elements(self, other, (x, y) => x == y)
}

///|
/// Elementwise inequality.
pub fn Tensor::ne(self : Tensor, other : Tensor) -> Mask raise TensorError {
  compare_elements(self, other, (x, y) => x != y)
}

///|
/// Elementwise strict less-than.
pub fn Tensor::lt(self : Tensor, other : Tensor) -> Mask raise TensorError {
  compare_elements(self, other, (x, y) => x < y)
}

///|
/// Elementwise less-than-or-equal.
pub fn Tensor::le(self : Tensor, other : Tensor) -> Mask raise TensorError {
  compare_elements(self, other, (x, y) => x <= y)
}

///|
/// Elementwise strict greater-than.
pub fn Tensor::gt(self : Tensor, other : Tensor) -> Mask raise TensorError {
  other.lt(self)
}

///|
/// Elementwise greater-than-or-equal.
pub fn Tensor::ge(self : Tensor, other : Tensor) -> Mask raise TensorError {
  other.le(self)
}

///|
/// True where values are neither infinite nor NaN.
pub fn Tensor::is_finite(self : Tensor) -> Mask {
  let data = FixedArray::makei(self.numel(), i => {
    self.buf.read(self.layout.position(i)).is_finite()
  })
  { data, layout: Layout::dense(self.layout.shape), }
}

///|
fn[T : Real] finite_span(x : FixedArray[T], start : Int32, n : Int32) -> Bool {
  let input = x.mut_view()
  let mut valid = true
  for i in start..<(start + n) {
    valid = input.unsafe_get(i).widen().is_finite() && valid
  }
  valid
}

///|
/// Test finiteness without constructing a mask.
pub fn Tensor::all_finite(self : Tensor) -> Bool {
  capture_barrier("host read during capture (all_finite)")
  if self.is_contiguous() {
    let start = self.layout.offset
    match self.buf {
      Singles(x) => return finite_span(x, start, self.numel())
      Doubles(x) => return finite_span(x, start, self.numel())
      Compact(_, _) => ()
    }
  }
  for i in 0..<self.numel() {
    if !self.buf.read(self.layout.position(i)).is_finite() {
      return false
    }
  }
  true
}

///|
fn Mask::gate(
  self : Mask,
  g : Tensor,
  branch : Bool,
  target : Array[Int32],
) -> Tensor raise TensorError {
  let out = allocate_filled(self.layout.shape, 0.0, dtype=g.dtype())
  for i in 0..<self.layout.len {
    if self.data[self.layout.position(i)] == branch {
      out.buf.write(i, g.buf.read(g.layout.position(i)))
    }
  }
  out.sum_to(target)
}

///|
/// Choose a value from each branch without multiplying masked values by zero.
/// All three shapes broadcast. Only the chosen branch receives a gradient.
pub fn Mask::choose(
  condition : Mask,
  on_true : Tensor,
  on_false : Tensor,
) -> Tensor raise TensorError {
  check_dtype(on_true, on_false)
  let shape = broadcast_shape(
    condition.layout.shape,
    broadcast_shape(on_true.layout.shape, on_false.layout.shape),
  )
  let cond = condition.broadcast_to(shape)
  let a = on_true.layout.expand(shape)
  let b = on_false.layout.expand(shape)
  let result = allocate_filled(shape, 0.0, dtype=on_true.dtype())
  for i in 0..<result.numel() {
    result.buf.write(
      i,
      if cond.data[cond.layout.position(i)] {
        on_true.buf.read(a.position(i))
      } else {
        on_false.buf.read(b.position(i))
      },
    )
  }
  let edges : Array[Edge] = []
  if on_true.node is Some(parent) {
    let target = on_true.layout.shape
    edges.push({ parent, pullback: g => cond.gate(g, true, target), })
  }
  if on_false.node is Some(parent) {
    let target = on_false.layout.shape
    edges.push({ parent, pullback: g => cond.gate(g, false, target), })
  }
  result.with_edges(edges)
}

///|
/// Replace elements where the broadcast mask is true.
pub fn Tensor::masked_fill(
  self : Tensor,
  mask : Mask,
  value : Double,
) -> Tensor raise TensorError {
  mask.choose(scalar(value, dtype=self.dtype()), self)
}

///|
/// Permit key positions up to the query position plus the specified diagonal.
/// For cached decoding set diagonal to the number of preceding tokens.
pub fn causal_mask(
  queries : Int32,
  keys : Int32,
  diagonal~ : Int32 = 0,
) -> Mask raise TensorError {
  let shape = [queries, keys]
  let n = checked_numel(shape)
  let data = FixedArray::makei(n, i => i % keys - i / keys <= diagonal)
  { data, layout: Layout::dense(shape), }
}
