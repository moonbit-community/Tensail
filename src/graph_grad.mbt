///|
/// Record first-order vector-Jacobian products. Like Tensor::backward,
/// returned gradients are detached, including when replaying with tracked inputs.
/// Compiling the loss and gradients together lets the scheduler see every
/// saved value and its last use. No backward pass runs on the host at replay.
pub fn Graph::gradients(
  self : Graph,
  output : Expr,
  inputs : ArrayView[Expr],
  seed? : Expr,
) -> Array[Expr] raise TensorError {
  self.check_owner(output)
  let n = output.id + 1
  // Mark only paths from the requested inputs. Frozen weights can still
  // contribute to a gradient without needing gradients of their own.
  let needed = Array::make(n, false)
  for input in inputs {
    self.check_owner(input)
    guard input.id < n else {
      raise GradientError("unreachable gradient input")
    }
    needed[input.id] = true
  }
  for i in 0..<n {
    if self.nodes[i].op is Detach {
      continue
    }
    for arg in self.nodes[i].args {
      if needed[arg] {
        needed[i] = true
      }
    }
  }
  let grads : Array[Expr?] = Array::make(n, None)
  let initial = match seed {
    Some(s) => {
      self.check_owner(s)
      guard s.dims() == output.dims() else {
        raise GradientError("seed shape must match the output shape")
      }
      s
    }
    None => {
      guard product(output.dims()) == 1 else {
        raise GradientError("a non-scalar output needs a gradient seed")
      }
      self.full(output.dims(), 1.0)
    }
  }
  grads[output.id] = Some(initial)
  // The graph grows during differentiation. Traverse only its original
  // prefix, once in reverse order, accumulating every use of a shared value.
  for id = n - 1; id >= 0; id = id - 1 {
    guard grads[id] is Some(g) else { continue }
    let y : Expr = { graph: self, id, }
    let node = self.nodes[id]
    if node.op is Detach {
      continue
    }
    for index, arg in node.args {
      if needed[arg] {
        let contribution = y.pullback(node, index, g)
        grads[arg] = match grads[arg] {
          Some(previous) => Some(previous.add(contribution))
          None => Some(contribution)
        }
      }
    }
  }
  Array::makei(inputs.length(), i => {
    guard grads[inputs[i].id] is Some(value) else {
      raise GradientError("unreachable gradient input \{i}")
    }
    value.detach()
  })
}

///|
fn Expr::sum_to(self : Expr, shape : Array[Int32]) -> Expr raise TensorError {
  let source = self.dims()
  if source == shape {
    return self
  }
  self.sum_axes(broadcast_axes(source, shape)).reshape(shape)
}

///|
fn Expr::pullback(
  self : Expr,
  node : Instruction,
  index : Int32,
  g : Expr,
) -> Expr raise TensorError {
  let x : Expr = { graph: self.graph, id: node.args[0], }
  match node.op {
    Input | Fill(_) | Detach => abort("a leaf has no differentiable parent")
    Random(_, Drop(_)) => self.graph.record(node.op, [g.id], g.dims())
    Random(_) => abort("a random source has no differentiable parent")
    // Straight-through derivative of operand rounding. The opposite
    // operand in the matrix pullback is still the rounded forward value.
    Pack(_) => g
    Reshape(_) => g.reshape(x.dims())
    Contiguous => g
    Expand => g.sum_to(x.dims())
    Permute(order) => g.reorder(inverse_order(order))
    Slice(slice) => self.graph.record(ScatterSlice(slice), [g.id], x.dims())
    ScatterSlice(slice) => g.slice_view(slice)
    Gather(spec) => spec.pullback(g, x.dims())
    Scatter(spec) =>
      if index == 1 {
        g
      } else {
        self.graph.record(Gather(spec), [g.id], x.dims())
      }
    Map(op) => op.pullback(x, self, g)
    Zip(op) => {
      let b : Expr = { graph: self.graph, id: node.args[1], }
      let partial = match (op, index) {
        (Plus, _) | (Minus, 0) => g
        (Minus, _) => g.scale(-1)
        (Times, 0) => g.mul(b)
        (Times, _) => g.mul(x)
        (Divide, 0) => g.div(b)
        (Divide, _) => g.mul(self).div(b).scale(-1)
      }
      partial.sum_to(if index == 0 { x.dims() } else { b.dims() })
    }
    Affine(_) if index == 2 => g.sum_to(self.graph.nodes[node.args[2]].shape)
    Convolve(spec, result) => {
      let b : Expr = { graph: self.graph, id: node.args[1], }
      spec.pullback(result, x, b, index, g)
    }
    Patches(h, w, fold) =>
      self.graph.record(Patches(h, w, !fold), [g.id], x.dims())
    Pooling(h, w, op) => {
      let args = if op is Maximum { [g.id, x.id] } else { [g.id] }
      self.graph.record(PoolGrad(h, w, op), args, x.dims())
    }
    PoolGrad(_) =>
      raise GradientError("only first-order gradients are supported")
    Matmul(dims) | Affine(dims) => {
      let b : Expr = { graph: self.graph, id: node.args[1], }
      dims.pullback(x, b, index, g)
    }
    Sum(axes~, mean~, ..) => {
      let shape = x.dims()
      let r = reduction(Layout::dense(shape), axes)
      let d = if mean && r.inner.len > 0 {
        g.scale(1.0 / r.inner.len.to_double())
      } else {
        g
      }
      // A scalar already broadcasts to every input shape.
      let aligned = if d.dims().is_empty() { d } else { d.reshape(r.keep) }
      aligned.broadcast_to(shape)
    }
    Normalize(suffix~, eps~, center~) =>
      self.graph.record(
        NormGrad(suffix~, eps~, center~),
        [x.id, g.id],
        x.dims(),
      )
    NormGrad(_) =>
      raise GradientError("only first-order gradients are supported")
    Softmax(kind) =>
      if self.dims().is_empty() {
        g.sub(g)
      } else if kind is LogProbabilities {
        let grad = self.graph.nodes[g.id]
        let total : Expr = if grad.single_target() {
          { graph: self.graph, id: grad.args[0], }
        } else {
          g.sum(axis=-1, keepdim=true)
        }
        g.sub(self.exp().mul(total))
      } else {
        self.mul(g.sub(g.mul(self).sum(axis=-1, keepdim=true)))
      }
  }
}

///|
fn Pointwise::pullback(
  self : Pointwise,
  x : Expr,
  y : Expr,
  g : Expr,
) -> Expr raise TensorError {
  match self {
    Scalar(Scale(v)) => g.scale(v)
    Scalar(Shift(_)) => g
    Scalar(Squared) => g.mul(x).scale(2)
    Scalar(Rectify) => g.mul(x.pointwise(Positive))
    Tanh => g.mul(y.square().scale(-1).shift(1))
    Sigmoid => g.mul(y).mul(y.scale(-1).shift(1))
    Softplus => g.mul(x.sigmoid())
    Absolute => g.mul(x.pointwise(AbsSlope))
    Clamp(low, high) => g.mul(x.pointwise(ClampSlope(low, high)))
    Silu => {
      let s = x.sigmoid()
      g.mul(s).mul(x.mul(s.scale(-1).shift(1)).shift(1))
    }
    Gelu => g.mul(x.pointwise(GeluSlope))
    Exp => g.mul(y)
    Log => g.div(x)
    Scalar(Root) => g.div(y.scale(2))
    GeluSlope | Positive | AbsSlope | ClampSlope(_) =>
      raise GradientError("only first-order gradients are supported")
  }
}

///|
/// Differentiate the logical operands and fold transposes into the products.
/// Promote vectors just for the contraction and restore the original rank
/// after summing broadcast batches.
fn GemmShape::pullback(
  self : GemmShape,
  x : Expr,
  y : Expr,
  index : Int32,
  grad : Expr,
) -> Expr raise TensorError {
  let a = if x.dims().length() == 1 { x.reshape([1, self.k]) } else { x }
  let b = if y.dims().length() == 1 { y.reshape([self.k, 1]) } else { y }
  let g = grad.reshape(self.batch + [self.m, self.n])
  if index == 0 {
    let da = if self.ta {
      b.matmul(g, transpose_a=self.tb, transpose_b=true)
    } else {
      g.matmul(b, transpose_b=!self.tb)
    }
    da.sum_to(a.dims()).reshape(x.dims())
  } else if !self.ta && !self.batch.is_empty() && b.dims().length() == 2 {
    // A shared right matrix receives one sum over every input row.
    // Separate batch products would materialize B×K×N intermediates
    // and narrow partial gradients before their final reduction.
    let rows = product(self.batch) * self.m
    let lhs = a.reshape([rows, self.k])
    let dy = g.reshape([rows, self.n])
    let db = if self.tb {
      dy.matmul(lhs, transpose_a=true)
    } else {
      lhs.matmul(dy, transpose_a=true)
    }
    db.reshape(y.dims())
  } else {
    let db = if self.tb {
      g.matmul(a, transpose_a=true, transpose_b=self.ta)
    } else {
      a.matmul(g, transpose_a=!self.ta)
    }
    db.sum_to(b.dims()).reshape(y.dims())
  }
}

///|
/// Append first-order gradients of one output in the requested input order.
/// With seed=true the final plan input supplies the cotangent, which can be
/// a loss scale for a scalar objective. Existing input positions are stable.
pub fn Plan::with_gradients(
  self : Plan,
  wrt : ArrayView[Int32],
  output~ : Int32 = 0,
  seed~ : Bool = false,
) -> Plan raise TensorError {
  guard output >= 0 && output < self.outputs.length() else {
    raise IndexError("invalid differentiation output")
  }
  let graph = Graph()
  let inputs = Array::makei(self.input_count, i => {
    graph.input(self.nodes[i].shape)
  })
  let targets = Array::makei(wrt.length(), i => {
    let index = wrt[i]
    guard index >= 0 && index < self.input_count else {
      raise IndexError("invalid differentiation input \{index}")
    }
    inputs[index]
  })
  let indices = self.index_shapes.map(shape => graph.index_input(shape))
  let values = graph.apply(self, inputs, indices~)
  let y = values[output]
  let cotangent = if seed { Some(graph.input(y.dims())) } else { None }
  values.append(graph.gradients(y, targets, seed?=cotangent))
  graph.compile(values)
}

///|
/// Cache the joint forward/backward specialization, including any
/// shape-dependent gradient reductions. A seed specification appends
/// one input to the contract. Use seed=[] for a runtime scalar scale.
pub fn DynamicPlan::with_gradients(
  self : DynamicPlan,
  wrt : ArrayView[Int32],
  output~ : Int32 = 0,
  seed? : Array[Dim],
) -> DynamicPlan raise TensorError {
  let spec = self.spec.copy()
  let n = spec.length()
  if seed is Some(shape) {
    spec.push(shape)
  }
  let seeded = seed is Some(_)
  let indices = wrt.to_owned()
  let build = self.build
  DynamicPlan::create(
    spec,
    self.capacity,
    signature => {
      let forward = if seeded {
        build({
          ..signature,
          shapes: signature.shapes[:n].to_owned(),
          samples: signature.samples.map(xs => xs[:n]),
        })
      } else {
        build(signature)
      }
      let joint = forward.with_gradients(indices, output~, seed=seeded)
      if seeded {
        joint.check_input(n, signature.shapes[n])
      }
      joint
    },
    index_spec=self.index_spec,
  )
}
