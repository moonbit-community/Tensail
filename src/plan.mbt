///|
/// Immutable snapshot of a graph. The first input_count nodes are the
/// positional arguments. Every remaining node contributes to an output.
struct Plan {
  nodes : Array[Instruction]
  input_count : Int32
  index_shapes : Array[Array[Int32]]
  sites : Int32
  outputs : Array[Int32]
  uses : Array[Int32]
  mixed : Bool
}

///|
/// Compile a reusable plan. All declared inputs retain their positions.
/// Returning the same output twice shares its storage.
pub fn Graph::compile(
  self : Graph,
  outputs : ArrayView[Expr],
) -> Plan raise TensorError {
  guard !outputs.is_empty() else {
    raise InvalidArgument("a plan needs at least one output")
  }
  for expr in outputs {
    self.check_owner(expr)
  }
  self.snapshot(outputs)
}

///|
/// Input shapes and graph ownership are already checked at public boundaries.
fn Graph::snapshot(self : Graph, outputs : ArrayView[Expr]) -> Plan {
  let uses = Array::make(self.nodes.length(), 0)
  for expr in outputs {
    uses[expr.id] += 1
  }
  // Appending an operation only references earlier values. A reverse scan
  // finds exactly the reachable instructions, even for deeply nested graphs.
  for i = uses.length() - 1; i >= 0; i = i - 1 {
    if uses[i] > 0 {
      for arg in self.nodes[i].args {
        uses[arg] += 1
      }
    }
  }
  let ids = Array::make(uses.length(), -1)
  let nodes = []
  let counts = []
  for i in self.inputs {
    ids[i] = nodes.length()
    nodes.push(self.nodes[i])
    counts.push(uses[i])
  }
  for i, node in self.nodes {
    if uses[i] > 0 && !(node.op is Input) {
      ids[i] = nodes.length()
      nodes.push({ ..node, args: node.args.map(arg => ids[arg]), })
      counts.push(uses[i])
    }
  }
  {
    nodes,
    input_count: self.inputs.length(),
    index_shapes: self.index_shapes.copy(),
    sites: if nodes.any(n => n.op is Random(_)) {
      self.sites
    } else {
      0
    },
    uses: counts,
    mixed: nodes.any(n => n.op is Pack(_)),
    outputs: Array::makei(outputs.length(), i => ids[outputs[i].id]),
  }
}

///|
/// Inline a fixed-shape plan at symbolic inputs. This makes dependencies
/// across repeated blocks visible to fusion, last-use analysis and VJPs.
/// Each call records one copy of the body, so use small, bounded blocks.
pub fn Graph::apply(
  self : Graph,
  plan : Plan,
  inputs : ArrayView[Expr],
  indices~ : ArrayView[IndexExpr] = [],
) -> Array[Expr] raise TensorError {
  plan.check_count(inputs.length())
  plan.check_index_count(indices.length())
  for i, ids in indices {
    self.check_indices(ids)
    plan.check_index_shape(i, ids.view.shape)
  }
  let ids = Array::makei(inputs.length(), i => {
    self.check_owner(inputs[i])
    plan.check_input(i, inputs[i].dims())
    inputs[i].id
  })
  // Sites are local to an invocation, shared by forward and backward.
  // Rebase a whole block at once so a second apply has disjoint draws.
  let base = self.reserve_sites(plan.sites)
  for i in plan.input_count..<plan.nodes.length() {
    let node = plan.nodes[i]
    let args = node.args.map(arg => ids[arg])
    let op = match node.op {
      Gather(spec) => Gather(spec.bind(indices))
      Scatter(spec) => Scatter(spec.bind(indices))
      Random(site, draw) => Random(base + site, draw)
      _ => node.op
    }
    ids.push(self.record(op, args, node.shape).id)
  }
  plan.outputs.map(id => { graph: self, id: ids[id], })
}

///|
/// Shapes in input declaration order.
pub fn Plan::input_shapes(self : Plan) -> Array[Array[Int32]] {
  Array::makei(self.input_count, i => self.nodes[i].shape.copy())
}

///|
/// Shapes in output request order.
pub fn Plan::output_shapes(self : Plan) -> Array[Array[Int32]] {
  self.outputs.map(i => self.nodes[i].shape.copy())
}

///|
fn Plan::check_count(self : Plan, count : Int32) -> Unit raise TensorError {
  guard count == self.input_count else {
    raise InvalidArgument(
      "plan expects \{self.input_count} inputs, got \{count}",
    )
  }
}

///|
fn Plan::check_input(
  self : Plan,
  i : Int32,
  shape : Array[Int32],
) -> Unit raise TensorError {
  guard self.nodes[i].shape == shape else {
    raise ShapeError("shape mismatch for input \{i}")
  }
}

///|
/// A plan containing Pack requires Float32 source tensors. Shape-only
/// specialization can defer this check until concrete inputs are bound.
fn Plan::check_precision(
  self : Plan,
  inputs : ArrayView[Tensor]?,
) -> Unit raise TensorError {
  if self.mixed &&
    inputs is Some(xs) &&
    !xs.is_empty() &&
    xs[0].buf.dtype() != F32 {
    raise DTypeError("autocast requires Float32 inputs")
  }
}

///|
fn Pointwise::eval(self : Pointwise, x : Tensor) -> Tensor {
  match self {
    Scalar(Scale(value)) => x.scale(value)
    Scalar(Shift(value)) => x.shift(value)
    Scalar(Squared) => x.square()
    Scalar(Rectify) => x.relu()
    Tanh => x.tanh()
    Sigmoid => x.sigmoid()
    Softplus => x.softplus()
    Absolute => x.abs()
    AbsSlope => x.map_raw(abs_slope)
    Clamp(low, high) => x.clamp_valid(low, high)
    ClampSlope(low, high) => x.map_raw(v => clamp_slope(v, low, high))
    Silu => x.silu()
    Gelu => x.gelu()
    GeluSlope => vec_gelu_slope(x)
    Positive => x.map_raw(v => if v > 0.0 { 1.0 } else { 0.0 })
    Exp => x.exp()
    Log => x.log()
    Scalar(Root) => x.sqrt()
  }
}

///|
fn Instruction::eval(
  self : Instruction,
  values : Array[Tensor?],
  dtype : DType,
  indices : ArrayView[Indices],
  key : RandomKey?,
) -> Tensor raise TensorError {
  fn arg(i : Int32) -> Tensor {
    values[self.args[i]].unwrap()
  }
  match self.op {
    Input => abort("input in plan body")
    Fill(value) => full(self.shape, value, dtype~)
    Random(site, draw) =>
      draw.sample(
        key.unwrap(),
        site,
        self.shape,
        dtype,
        if self.args.is_empty() {
          None
        } else {
          Some(arg(0))
        },
      )
    Reshape(copy~) => arg(0).do_reshape(self.shape, copy~)
    Contiguous => arg(0).contiguous()
    Detach => arg(0).detach()
    Expand => arg(0).broadcast_to(self.shape)
    Permute(order) => arg(0).permute(order)
    Slice(slice) => arg(0).slice_view(slice)
    ScatterSlice(slice) => slice.scatter(arg(0), self.shape)
    Gather(spec) => {
      let ids = spec.ids.resolve(indices)
      match spec.mode {
        Grid => arg(0).gather(spec.axis, ids)
        Select => arg(0).take(spec.axis, ids)
        Lookup(pad, scale) =>
          arg(0).embedding(ids, padding_idx?=pad, scale_grad_by_freq=scale)
      }
    }
    Scatter(spec) => {
      if spec.mode is Lookup(pad, _) {
        return embedding_sum(self.shape, spec.ids.resolve(indices), arg(0), pad)
      }
      let base = if self.args.length() == 1 {
        zeros(self.shape, dtype~)
      } else {
        arg(1)
      }
      let ids = spec.grid(self.shape).resolve(indices)
      base.scatter_add(spec.axis, ids, arg(0).reshape(ids.layout.shape))
    }
    Map(op) => op.eval(arg(0))
    Zip(op) => arg(0).binary(arg(1), op)
    Pack(kind) => arg(0).round_operand(kind)
    Convolve(spec, result) => spec.eval(result, arg(0), arg(1))
    Patches(h, w, fold) => arg(0).patches(h, w, fold)
    Pooling(h, w, op) => arg(0).pooled(self.shape, h, w, op)
    PoolGrad(h, w, op) => {
      let g = arg(0)
      let winners = if op is Maximum {
        let positions = FixedArray::make(g.numel(), 0)
        ignore(pool_apply(arg(1), g.layout.shape, h, w, op, false, positions))
        positions
      } else {
        []
      }
      pool_apply(g, self.shape, h, w, op, true, winners)
    }
    Affine(dims) => {
      let a = if dims.ta { arg(0).t() } else { arg(0) }
      let w = if dims.tb { arg(1) } else { arg(1).t() }
      a.linear(w, bias=arg(2))
    }
    Matmul(dims) => {
      let a = if dims.ta { arg(0).t() } else { arg(0) }
      let b = if dims.tb { arg(1).t() } else { arg(1) }
      a.matmul(b)
    }
    Sum(axes~, keepdim~, mean~) => arg(0).reduce_sum(axes, keepdim, mean)
    NormGrad(suffix~, eps~, center~) =>
      arg(0).normalize_suffix(suffix, eps, center, adjoint=arg(1))
    Normalize(suffix~, eps~, center~) =>
      arg(0).normalize_suffix(suffix, eps, center)
    Softmax(kind) => arg(0).normalize(-1, kind)
  }
}

///|
/// Execute on host tensors. Untracked plans can tile arithmetic chains
/// through a single scratch buffer. Tracked inputs preserve eager gradient
/// edges. Pass fuse=false to replay one operation at a time.
pub fn Plan::run(
  self : Plan,
  inputs : ArrayView[Tensor],
  indices~ : ArrayView[Indices] = [],
  key? : RandomKey,
  fuse~ : Bool = true,
) -> Array[Tensor] raise TensorError {
  capture_forbidden("compose existing plans with Graph::apply")
  self.check_count(inputs.length())
  self.check_key(key)
  self.check_index_count(indices.length())
  for i, ids in indices {
    self.check_index_shape(i, ids.layout.shape)
  }
  let values = Array::make(self.nodes.length(), None)
  let mut tracking = false
  for i, x in inputs {
    self.check_input(i, x.layout.shape)
    check_dtype(inputs[0], x)
    tracking = tracking || x.requires_grad()
    values[i] = Some(x)
  }
  let dtype = if inputs.is_empty() { F32 } else { inputs[0].dtype() }
  self.check_precision(Some(inputs))
  let tile = fuse && !tracking && (dtype == F32 || dtype == F64)
  let remaining = self.uses.copy()
  let mut i = self.input_count
  while i < self.nodes.length() {
    let end = if tile { self.chain_end(i) } else { i }
    values[end] = Some(
      if i == end {
        self.nodes[i].eval(values, dtype, indices, key)
      } else {
        run_chain(self.nodes[i:end + 1], values, dtype)
      },
    )
    for j in i..<(end + 1) {
      for arg in self.nodes[j].args {
        remaining[arg] -= 1
        if remaining[arg] == 0 {
          values[arg] = None
        }
      }
    }
    i = end + 1
  }
  self.outputs.map(i => values[i].unwrap())
}
