///|
/// ASCII character codes identify explicit axes. The parser represents an
/// ellipsis by 0 until the operand rank is known, then uses -rank .. -1
/// so ellipses of different widths align from the right.
fn subscripts(text : StringView) -> Array[Int32] raise TensorError {
  let ids = []
  let mut dots = 0
  for c in text {
    if c == '.' {
      dots += 1
      if dots == 3 {
        guard !ids.contains(0) else {
          raise InvalidArgument("repeated ellipsis")
        }
        ids.push(0)
        dots = 0
      }
    } else if dots != 0 {
      raise InvalidArgument("incomplete ellipsis")
    } else if c.is_ascii_alphabetic() {
      ids.push(c.to_int())
    } else if !c.is_ascii_whitespace() {
      raise InvalidArgument("invalid einsum subscript")
    }
  }
  guard dots == 0 else { raise InvalidArgument("incomplete ellipsis") }
  ids
}

///|
fn expand_ellipsis(labels : Array[Int32], width : Int32) -> Array[Int32] {
  if labels.search(0) is Some(index) {
    let extra = Array::makei(width, i => i - width)
    labels[:index].to_owned() + extra + labels[index + 1:].to_owned()
  } else {
    labels
  }
}

///|
fn Term::diagonals(
  input : Tensor,
  labels : Array[Int32],
) -> Term raise TensorError {
  let mut value = input
  let mut i = 0
  while i < labels.length() {
    let id = labels[i]
    if labels.search(id) is Some(first) && first < i {
      guard value.size(first) == value.size(i) else {
        raise ShapeError("repeated einsum subscripts require equal dimensions")
      }
      value = value.diagonal(axis1=first, axis2=i)
      ignore(labels.remove(i))
      ignore(labels.remove(first))
      labels.push(id)
      i -= 1
    } else {
      i += 1
    }
  }
  { value, labels, }
}

///|
/// Einstein summation. Supports explicit or inferred output, ellipses,
/// broadcast axes, repeated labels and scalar operands. Multiple operands
/// are contracted left to right, reducing each axis at its last use.
pub fn einsum(
  equation : String,
  operands : ArrayView[Tensor],
) -> Tensor raise TensorError {
  let parts = equation.split("->").to_array()
  guard !operands.is_empty() && parts.length() <= 2 else {
    raise InvalidArgument("invalid einsum equation or empty operand list")
  }
  let inputs = parts[0].split(",").to_array()
  guard inputs.length() == operands.length() else {
    raise InvalidArgument("einsum operand count differs from the equation")
  }
  let counts : Map[Int32, Int32] = Map([])
  let mut widest = 0
  let terms = []
  for i, tensor in operands {
    check_dtype(operands[0], tensor)
    let ids = subscripts(inputs[i])
    let width = tensor.rank() -
      ids.length() +
      (if ids.contains(0) { 1 } else { 0 })
    guard width >= 0 && (width == 0 || ids.contains(0)) else {
      raise ShapeError("einsum subscripts do not match operand rank")
    }
    widest = widest.max(width)
    let labels = expand_ellipsis(ids, width)
    for id in labels {
      counts[id] = counts.get_or_default(id, 0) + 1
    }
    terms.push(Term::diagonals(tensor, labels))
  }
  let output = if parts.length() == 2 {
    let ids = expand_ellipsis(subscripts(parts[1]), widest)
    for i, id in ids {
      guard counts.contains(id) && ids.search(id) == Some(i) else {
        raise InvalidArgument("unknown or repeated einsum output subscript")
      }
    }
    ids
  } else {
    let ids = []
    for id, count in counts {
      if id < 0 || count == 1 {
        ids.push(id)
      }
    }
    ids.sort()
    ids
  }
  let mut result = terms[0]
  for i in 1..<terms.length() {
    let keep = output.copy()
    for term in terms[i + 1:] {
      keep.append(term.labels)
    }
    result = contract(result, terms[i], keep)
  }
  result.reduce(output).reorder(output)
}
