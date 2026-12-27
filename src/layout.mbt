///|
/// Shape, indexing and graph errors are recoverable at the call site.
#derive(Debug, Eq)
pub(all) suberror TensorError {
  ShapeError(String)
  AxisError(Int32, Int32)
  IndexError(String)
  DTypeError(String)
  GradientError(String)
  LinearAlgebraError(String)
  DeviceError(String)
  CaptureError(String)
  InvalidArgument(String)
}

///|
/// Offsets and strides count elements. Metadata is immutable after construction.
/// Every reachable offset of a nonempty layout fits its backing buffer.
priv struct Layout {
  shape : Array[Int32]
  strides : Array[Int32]
  offset : Int32
  len : Int32
  contiguous : Bool
}

///|
/// Bound the product even across zero axes. Removing a zero-length axis in a
/// reduction must still leave a representable result and representable strides.
fn checked_numel(shape : ArrayView[Int32]) -> Int32 raise TensorError {
  let mut n = 1
  let mut empty = false
  for d in shape {
    guard d >= 0 else { raise ShapeError("negative dimension \{d}") }
    if d == 0 {
      empty = true
    } else {
      guard n <= @int.MAX_VALUE / d else {
        raise ShapeError("shape exceeds the 32-bit element limit")
      }
      n *= d
    }
  }
  if empty {
    0
  } else {
    n
  }
}

///|
fn axis_index(axis : Int32, rank : Int32) -> Int32 raise TensorError {
  let i = if axis < 0 { axis + rank } else { axis }
  guard i >= 0 && i < rank else { raise AxisError(axis, rank) }
  i
}

///|
fn index_at(index : Int32, size : Int32) -> Int32 raise TensorError {
  let i = if index < 0 { index + size } else { index }
  guard i >= 0 && i < size else {
    raise IndexError("index \{index} out of bounds for size \{size}")
  }
  i
}

///|
/// Internal shapes have already passed checked_numel, or are subshapes.
fn product(shape : ArrayView[Int32]) -> Int32 {
  let mut n = 1
  for d in shape {
    n *= d
  }
  n
}

///|
fn Layout::dense(shape : Array[Int32], offset~ : Int32 = 0) -> Layout {
  let strides = Array::make(shape.length(), 1)
  let mut stride = 1
  let mut empty = false
  for i = shape.length() - 1; i >= 0; i = i - 1 {
    strides[i] = stride
    if shape[i] == 0 {
      empty = true
    } else {
      stride *= shape[i]
    }
  }
  {
    shape,
    strides,
    offset,
    len: if empty {
      0
    } else {
      stride
    },
    contiguous: true,
  }
}

///|
fn Layout::view(
  shape : Array[Int32],
  strides : Array[Int32],
  offset : Int32,
) -> Layout {
  let mut n = 1
  let mut contiguous = true
  for i = shape.length() - 1; i >= 0; i = i - 1 {
    if shape[i] > 1 && strides[i] != n {
      contiguous = false
    }
    n *= shape[i]
  }
  { shape, strides, offset, len: n, contiguous: n == 0 || contiguous, }
}

///|
/// Translate a valid row-major logical index into a storage position.
fn Layout::position(self : Layout, i : Int32) -> Int32 {
  if self.contiguous {
    return self.offset + i
  }
  let mut rest = i
  let mut position = self.offset
  for axis = self.shape.length() - 1; axis >= 0 && rest != 0; axis = axis - 1 {
    let d = self.shape[axis]
    position += rest % d * self.strides[axis]
    rest /= d
  }
  position
}

///|
fn Layout::locate(
  self : Layout,
  indices : ArrayView[Int32],
) -> Int32 raise TensorError {
  guard indices.length() == self.shape.length() else {
    raise IndexError(
      "expected \{self.shape.length()} indices, got \{indices.length()}",
    )
  }
  let mut pos = self.offset
  for i, index in indices {
    pos += index_at(index, self.shape[i]) * self.strides[i]
  }
  pos
}

///|
/// Align from the right. A singleton expands to zero when paired with zero.
fn broadcast_shape(
  a : ArrayView[Int32],
  b : ArrayView[Int32],
) -> Array[Int32] raise TensorError {
  let rank = a.length().max(b.length())
  let out = Array::make(rank, 1)
  for i in 0..<rank {
    let ai = i - (rank - a.length())
    let bi = i - (rank - b.length())
    let x = if ai < 0 { 1 } else { a[ai] }
    let y = if bi < 0 { 1 } else { b[bi] }
    guard x == y || x == 1 || y == 1 else {
      raise ShapeError("cannot broadcast dimensions \{x} and \{y} at axis \{i}")
    }
    out[i] = if x == 1 { y } else { x }
  }
  ignore(checked_numel(out))
  out
}

///|
fn Layout::expand(
  self : Layout,
  shape : Array[Int32],
) -> Layout raise TensorError {
  if self.shape == shape {
    return self
  }
  let lead = shape.length() - self.shape.length()
  guard lead >= 0 else { raise ShapeError("cannot broadcast to a lower rank") }
  let strides = Array::make(shape.length(), 0)
  for i, d in self.shape {
    if d == shape[i + lead] {
      strides[i + lead] = self.strides[i]
    } else if d != 1 {
      raise ShapeError("cannot expand size \{d} to \{shape[i + lead]}")
    }
  }
  Layout::view(shape, strides, self.offset)
}

///|
/// Longest trailing block whose logical indices advance by a constant stride.
/// A broadcast inner axis has stride zero, a flipped one has negative stride.
fn Layout::run(self : Layout) -> (Int32, Int32) {
  if self.contiguous {
    return (self.len, 1)
  }
  let mut block = 1
  let mut step = 0
  for i = self.shape.length() - 1; i >= 0; i = i - 1 {
    let size = self.shape[i]
    if size == 1 {
      continue
    }
    if block == 1 {
      step = self.strides[i]
    } else if self.strides[i] != step * block {
      break
    }
    block *= size
  }
  (block, step)
}

///|
fn inferred_shape(
  request : ArrayView[Int32],
  n : Int32,
) -> Array[Int32] raise TensorError {
  let shape = request.to_owned()
  let mut hole = -1
  for i, d in request {
    if d == -1 {
      guard hole == -1 else {
        raise ShapeError("only one dimension can be inferred")
      }
      hole = i
      shape[i] = 1
    }
  }
  let count = checked_numel(shape)
  if hole >= 0 {
    guard count > 0 && n % count == 0 else {
      raise ShapeError("cannot infer a unique dimension")
    }
    shape[hole] = n / count
  } else if count != n {
    raise ShapeError("reshape changes the element count from \{n} to \{count}")
  }
  shape
}

///|
/// A reshape can split or join axes within an affine run. Crossing a stride
/// discontinuity would require moving elements, so view() must reject it.
fn Layout::reshape_view(self : Layout, shape : Array[Int32]) -> Layout? {
  if self.contiguous {
    return Some(Layout::dense(shape, offset=self.offset))
  }
  let strides = Array::make(shape.length(), 1)
  let mut j = shape.length() - 1
  let mut i = self.shape.length() - 1
  while i >= 0 {
    if self.shape[i] == 1 {
      i -= 1
      continue
    }
    let step = self.strides[i]
    let mut span = self.shape[i]
    i -= 1
    while i >= 0 && (self.shape[i] == 1 || self.strides[i] == span * step) {
      span *= self.shape[i]
      i -= 1
    }
    let mut used = 1
    while j >= 0 && (used < span || shape[j] == 1) {
      if shape[j] > 1 {
        strides[j] = step * used
      }
      used *= shape[j]
      j -= 1
    }
    if span != used {
      return None
    }
  }
  Some(Layout::view(shape, strides, self.offset))
}

///|
/// Validate two shapes and return their right-aligned broadcast result.
pub fn broadcast_shapes(
  a : ArrayView[Int32],
  b : ArrayView[Int32],
) -> Array[Int32] raise TensorError {
  ignore(checked_numel(a))
  ignore(checked_numel(b))
  broadcast_shape(a, b)
}
