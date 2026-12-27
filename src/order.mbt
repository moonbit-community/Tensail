///|
/// Prefer the earlier input position on ties. NaNs sort after +infinity
/// in ascending order and before +infinity in descending order.
fn precedes(
  x : Double,
  i : Int32,
  y : Double,
  j : Int32,
  descending : Bool,
) -> Bool {
  if x.is_nan() != y.is_nan() {
    x.is_nan() == descending
  } else if x == y || x.is_nan() {
    i < j
  } else if descending {
    x > y
  } else {
    x < y
  }
}

///|
/// Keep the worst selected element at the root. The same heap orders the
/// final selection. Only k indices are needed, even for a large vocabulary.
fn select_indices(
  values : Buffer,
  offset : Int32,
  step : Int32,
  width : Int32,
  heap : FixedArray[Int32],
  descending : Bool,
) -> Unit {
  let k = heap.length()
  fn better(i : Int32, j : Int32) -> Bool {
    precedes(
      values.read(offset + i * step),
      i,
      values.read(offset + j * step),
      j,
      descending,
    )
  }
  fn sift(start : Int32, n : Int32) -> Unit {
    let mut root = start
    let item = heap[root]
    while root < n / 2 {
      let mut child = root * 2 + 1
      if child + 1 < n && better(heap[child], heap[child + 1]) {
        child += 1
      }
      if !better(item, heap[child]) {
        break
      }
      heap[root] = heap[child]
      root = child
    }
    heap[root] = item
  }
  for i in 0..<k {
    heap[i] = i
  }
  for i = k / 2 - 1; i >= 0; i = i - 1 {
    sift(i, k)
  }
  for i in k..<width {
    if better(i, heap[0]) {
      heap[0] = i
      sift(0, k)
    }
  }
  for n = k - 1; n > 0; n = n - 1 {
    heap.swap(0, n)
    sift(0, n)
  }
}

///|
fn Tensor::ranked(
  self : Tensor,
  axis : Int32,
  k : Int32,
  descending : Bool,
) -> Indices raise TensorError {
  let width = self.layout.shape[axis]
  guard k >= 0 && k <= width else {
    raise InvalidArgument(
      "selection count must lie between zero and the axis size",
    )
  }
  let shape = self.shape()
  shape[axis] = k
  let layout = Layout::dense(shape)
  let data = FixedArray::make(layout.len, 0)
  if layout.len > 0 {
    let source = reduction(self.layout, [axis]).outer
    let target = reduction(layout, [axis]).outer
    let heap = FixedArray::make(k, 0)
    for row in 0..<source.len {
      select_indices(
        self.buf,
        source.position(row),
        self.layout.strides[axis],
        width,
        heap,
        descending,
      )
      let base = target.position(row)
      for i in 0..<k {
        data[base + i * layout.strides[axis]] = heap[i]
      }
    }
  }
  { data, layout, }
}

///|
/// Return the k largest (or smallest) values and their indices in order.
/// Ties select earlier positions. Backward routes gradients to the chosen
/// positions, even when another value ties at the cutoff.
pub fn Tensor::topk(
  self : Tensor,
  k : Int32,
  axis~ : Int32 = -1,
  largest~ : Bool = true,
) -> (Tensor, Indices) raise TensorError {
  let a = axis_index(axis, self.rank())
  let ids = self.ranked(a, k, largest)
  (self.gather(a, ids), ids)
}

///|
/// Stable sort indices along an axis. Ascending order places NaNs last.
pub fn Tensor::argsort(
  self : Tensor,
  axis~ : Int32 = -1,
  descending~ : Bool = false,
) -> Indices raise TensorError {
  let a = axis_index(axis, self.rank())
  self.ranked(a, self.layout.shape[a], descending)
}

///|
/// Stable sorted values and their source indices.
pub fn Tensor::sort(
  self : Tensor,
  axis~ : Int32 = -1,
  descending~ : Bool = false,
) -> (Tensor, Indices) raise TensorError {
  let ids = self.argsort(axis~, descending~)
  (self.gather(axis, ids), ids)
}

///|
/// Inclusive prefix sum. Accumulate in Double, even for Float32 storage.
/// Its adjoint is the inclusive suffix sum.
pub fn Tensor::cumsum(
  self : Tensor,
  axis~ : Int32 = -1,
) -> Tensor raise TensorError {
  let a = axis_index(axis, self.rank())
  if self.numel() == 0 {
    return self
  }
  let result = allocate_filled(self.layout.shape, 0.0, dtype=self.dtype())
  let source = reduction(self.layout, [a]).outer
  let target = reduction(result.layout, [a]).outer
  for row in 0..<source.len {
    let start = source.position(row)
    let base = target.position(row)
    let mut total = 0.0
    for i in 0..<self.layout.shape[a] {
      total += self.buf.read(start + i * self.layout.strides[a])
      result.buf.write(base + i * result.layout.strides[a], total)
    }
  }
  result.with_parent(self, g => g.flip(a).cumsum(axis=a).flip(a))
}
