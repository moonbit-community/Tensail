///|
/// IDs are per MoonBit runtime. No global graph or list of live tensors is kept.
let last_id : @ref.Ref[Int64] = @ref.Ref(0L)

///|
priv struct Node {
  id : Int64
  edges : Array[Edge]
}

///|
priv struct Edge {
  parent : Node
  pullback : (Tensor) -> Tensor raise TensorError
}

///|
fn new_node(edges : Array[Edge]) -> Node {
  last_id.val += 1L
  { id: last_id.val, edges, }
}

///|
/// Whether this tensor participates in reverse-mode differentiation.
pub fn Tensor::requires_grad(self : Tensor) -> Bool {
  capture_barrier("capture cannot depend on requires_grad")
  self.node is Some(_)
}

///|
/// Return a view disconnected from the current graph.
pub fn Tensor::detach(self : Tensor) -> Tensor {
  if self.node is Some(_) || recording.val is Some(_) {
    let view = { ..self, node: None, }
    view.observed(self, x => x.detach())
  } else {
    self
  }
}

///|
/// Start tracking an untracked input. Use detach().track() for a fresh leaf.
pub fn Tensor::track(self : Tensor) -> Tensor {
  capture_barrier("capture does not support new gradient leaves")
  if self.requires_grad() {
    self
  } else {
    { ..self, node: Some(new_node([])), }
  }
}

///|
fn Tensor::with_edges(self : Tensor, edges : Array[Edge]) -> Tensor {
  if edges.is_empty() {
    self
  } else {
    { ..self, node: Some(new_node(edges)), }
  }
}

///|
fn Tensor::with_parent(
  self : Tensor,
  input : Tensor,
  pullback : (Tensor) -> Tensor raise TensorError,
) -> Tensor {
  match input.node {
    None => self
    Some(parent) => self.with_edges([{ parent, pullback, }])
  }
}

///|
/// Gradients belong to one backward pass and are keyed by graph identity.
/// They hold no links back to the forward graph.
struct Gradients {
  values : Map[Int64, Tensor]
}

///|
/// Look up a gradient. Unreachable inputs and discarded intermediates return None.
pub fn Gradients::find(self : Gradients, input : Tensor) -> Tensor? {
  match input.node {
    None => None
    Some(node) => self.values.get(node.id)
  }
}

///|
/// Require a gradient. Fresh leaves (including updated parameters) have new IDs.
pub fn Gradients::get(
  self : Gradients,
  input : Tensor,
) -> Tensor raise TensorError {
  guard self.find(input) is Some(result) else {
    raise GradientError("no gradient for this tensor in this backward pass")
  }
  result
}

///|
fn Gradients::accumulate(
  self : Gradients,
  id : Int64,
  grad : Tensor,
) -> Unit raise TensorError {
  self.values[id] = match self.values.get(id) {
    Some(old) => old.add(grad)
    None => grad
  }
}

///|
/// Add gradients from independent passes, e.g. over micro-batches.
pub fn Gradients::add(
  self : Gradients,
  other : Gradients,
) -> Gradients raise TensorError {
  let result = { values: self.values.copy(), }
  for id, grad in other.values {
    result.accumulate(id, grad)
  }
  result
}

///|
/// Compute first-order vector-Jacobian products without mutating the graph.
/// Supply seed for a non-scalar output. By default only leaf gradients survive.
pub fn Tensor::backward(
  self : Tensor,
  seed? : Tensor,
  retain_intermediates~ : Bool = false,
) -> Gradients raise TensorError {
  capture_forbidden("differentiate after capturing the forward")
  guard self.node is Some(root) else {
    raise GradientError("backward requires a tracked output")
  }
  let initial = match seed {
    Some(g) => {
      check_dtype(self, g)
      guard g.layout.shape == self.layout.shape else {
        raise GradientError("seed shape must match the output shape")
      }
      g.detach()
    }
    None => {
      guard self.numel() == 1 else {
        raise GradientError("a non-scalar output needs a gradient seed")
      }
      ones(self.layout.shape, dtype=self.dtype())
    }
  }
  // Count incoming edges, including repeated uses such as x * x. This also
  // discovers shared subgraphs without recursive walks or permanent visit flags.
  let pending : Map[Int64, Int32] = Map([])
  let stack = [root]
  while stack.pop() is Some(node) {
    for edge in node.edges {
      let id = edge.parent.id
      let count = pending.get_or_default(id, 0)
      if count == 0 {
        stack.push(edge.parent)
      }
      pending[id] = count + 1
    }
  }
  let grads : Gradients = { values: Map([]), }
  grads.values[root.id] = initial
  stack.push(root)
  while stack.pop() is Some(node) {
    if node.edges.is_empty() {
      continue
    }
    let g = grads.values[node.id]
    if !retain_intermediates {
      grads.values.remove(node.id)
    }
    for edge in node.edges {
      let id = edge.parent.id
      grads.accumulate(id, (edge.pullback)(g))
      let left = pending[id] - 1
      pending[id] = left
      if left == 0 {
        stack.push(edge.parent)
      }
    }
  }
  grads
}
