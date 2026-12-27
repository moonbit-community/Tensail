///|
/// Every label in a term is unique. Repeated subscripts are extracted as
/// diagonals before reaching the contraction planner.
priv struct Term {
  value : Tensor
  labels : Array[Int32]
}

///|
fn Term::reorder(self : Term, order : Array[Int32]) -> Tensor raise TensorError {
  if self.labels == order {
    return self.value
  }
  let axes = order.map(label => {
    guard self.labels.search(label) is Some(i) else {
      raise ShapeError("output subscript missing from input")
    }
    i
  })
  self.value.permute(axes)
}

///|
/// Drop dimensions at their last use, before forming a larger intermediate.
fn Term::reduce(self : Term, keep : Array[Int32]) -> Term raise TensorError {
  let axes = []
  let labels = []
  for i, id in self.labels {
    if keep.contains(id) {
      labels.push(id)
    } else {
      axes.push(i)
    }
  }
  { value: self.value.sum_axes(axes), labels, }
}

///|
/// Lower a contraction to [...batch, left, contracted] @
/// [...batch, contracted, right]. A missing or singleton contracted axis
/// can be reduced on its owner alone without repeating the other operand.
fn contract(
  first : Term,
  second : Term,
  keep : Array[Int32],
) -> Term raise TensorError {
  let a = first.reduce(keep + second.labels)
  let b = second.reduce(keep + first.labels)
  let shared = a.labels.filter(i => b.labels.contains(i))
  let batch = shared.filter(i => keep.contains(i))
  let contracted = shared.filter(i => !keep.contains(i))
  let left = a.labels.filter(i => !shared.contains(i))
  let right = b.labels.filter(i => !shared.contains(i))
  let x = a.reorder(batch + left + contracted)
  let y = b.reorder(batch + contracted + right)
  let labels = batch + left + right
  let rank = batch.length()
  let start = rank + left.length()
  let end = rank + contracted.length()
  let xs = x.layout.shape
  let ys = y.layout.shape
  let rows = xs[rank:start].to_owned()
  let cols = ys[end:].to_owned()
  let bx = xs[:rank].to_owned()
  let by = ys[:rank].to_owned()
  if contracted.is_empty() {
    let u = x.reshape(xs + Array::make(right.length(), 1))
    let v = y.reshape(by + Array::make(left.length(), 1) + cols)
    return { value: u.mul(v), labels, }
  }
  let sum_x = []
  let sum_y = []
  for j in 0..<contracted.length() {
    let n = xs[start + j]
    let m = ys[rank + j]
    if n == m {
      continue
    }
    if n == 1 {
      sum_y.push(rank + j)
    } else if m == 1 {
      sum_x.push(start + j)
    } else {
      raise ShapeError("incompatible contraction dimensions")
    }
  }
  let x = x.sum_axes(sum_x, keepdim=true)
  let y = y.sum_axes(sum_y, keepdim=true)
  let k = product(x.layout.shape[start:])
  let u = x.reshape(bx + [product(rows), k])
  let v = y.reshape(by + [k, product(cols)])
  let result = u.matmul(v)
  let shape = result.layout.shape[:rank].to_owned() + rows + cols
  { value: result.reshape(shape), labels, }
}

///|
/// Sum products over corresponding pairs of axes. The result lists the
/// uncontracted axes of the left operand, then those of the right operand.
pub fn Tensor::tensordot(
  self : Tensor,
  other : Tensor,
  left_axes : ArrayView[Int32],
  right_axes : ArrayView[Int32],
) -> Tensor raise TensorError {
  guard left_axes.length() == right_axes.length() else {
    raise ShapeError("tensordot axis lists must have equal lengths")
  }
  check_dtype(self, other)
  let a = Array::makei(self.rank(), i => i)
  let b = Array::makei(other.rank(), i => i + self.rank())
  let reduced = []
  for i, axis in left_axes {
    let l = axis_index(axis, self.rank())
    let r = axis_index(right_axes[i], other.rank())
    guard !reduced.contains(l) && b[r] >= self.rank() else {
      raise ShapeError("tensordot axes must be unique")
    }
    guard self.layout.shape[l] == other.layout.shape[r] else {
      raise ShapeError("tensordot axes must match in size")
    }
    b[r] = l
    reduced.push(l)
  }
  let keep = (a + b).filter(i => !reduced.contains(i))
  contract({ value: self, labels: a, }, { value: other, labels: b, }, keep).value
}
