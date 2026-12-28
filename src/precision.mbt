///|
/// Only a matrix product or convolution input can be packed. Public values, bias,
/// reductions, softmax and normalization all retain single precision.
fn Expr::pack(self : Expr, kind : Half) -> Expr {
  self.graph.record(Pack(kind), [self.id], self.dims())
}

///|
fn operand_kind(dtype : DType) -> Half raise TensorError {
  guard dtype is (F16 | BF16) else {
    raise DTypeError("autocast expects F16 or BF16")
  }
  packed_format(dtype)
}

///|
/// Round operands of matrix products and convolutions. Accumulation and
/// outputs remain Float32. Apply after with_gradients to autocast the
/// backward products too. Reapplying replaces the previous packing policy.
pub fn Plan::autocast(self : Plan, dtype : DType) -> Plan raise TensorError {
  self.lower_products(Some(operand_kind(dtype)))
}

///|
/// Float32 backends can split an affine projection into a product and a
/// fusible bias addition. A new precision policy also replaces prior packs.
fn Plan::lower_products(self : Plan, kind : Half?) -> Plan {
  if kind is None && !self.nodes.any(node => node.op is Affine(_)) {
    return self
  }
  let graph = Graph()
  graph.index_shapes.append(self.index_shapes)
  graph.sites = self.sites
  let values = Array::makei(self.input_count, i => {
    graph.record(Input, [], self.nodes[i].shape)
  })
  let packed : Map[Int32, Expr] = Map([])
  fn operand(x : Expr) -> Expr {
    guard kind is Some(format) else { return x }
    if packed.get(x.id) is Some(p) {
      return p
    }
    // Packing preserves logical order. Share it across the flattened
    // shapes used by weight gradients, but never bypass a no-copy view
    // whose stride check must still be performed on the original input.
    let mut source = x
    while graph.nodes[source.id].op is Reshape(copy=true) {
      source = { graph, id: graph.nodes[source.id].args[0], }
    }
    let base = packed.get_or_init(source.id, () => source.pack(format))
    if source.id == x.id {
      return base
    }
    let view = graph.record(Reshape(copy=true), [base.id], x.dims())
    packed[x.id] = view
    view
  }
  for i in self.input_count..<self.nodes.length() {
    let node = self.nodes[i]
    let result = match node.op {
      Pack(_) if kind is Some(_) => values[node.args[0]]
      Convolve(_) => {
        let args = node.args.map(id => operand(values[id]).id)
        graph.record(node.op, args, node.shape)
      }
      Matmul(dims) | Affine(dims) => {
        let a = operand(values[node.args[0]])
        let b = operand(values[node.args[1]])
        let y = graph.record(Matmul(dims), [a.id, b.id], node.shape)
        if node.op is Affine(_) {
          graph.record(Zip(Plus), [y.id, values[node.args[2]].id], node.shape)
        } else {
          y
        }
      }
      _ => graph.record(node.op, node.args.map(id => values[id].id), node.shape)
    }
    values.push(result)
  }
  graph.snapshot(self.outputs.map(id => values[id]))
}

///|
/// Independent cache with the same shape contract and builder.
pub fn DynamicPlan::autocast(
  self : DynamicPlan,
  dtype : DType,
) -> DynamicPlan raise TensorError {
  let kind = operand_kind(dtype)
  let build = self.build
  DynamicPlan::create(
    self.spec,
    self.capacity,
    signature => build(signature).lower_products(Some(kind)),
    index_spec=self.index_spec,
  )
}

///|
/// Host BLAS accepts single precision, so widen immediately after rounding
/// in one pass. Repeated products share this value until its final use.
fn Tensor::round_operand(self : Tensor, kind : Half) -> Tensor {
  guard self.buf is Singles(x) else { abort("autocast requires Float32") }
  let a = self.layout
  let out = raw_floats(a.len)
  if a.contiguous && kind is BFloat16 {
    let src = x.mut_view()
    let dst = out.mut_view()
    for i in 0..<a.len {
      dst.unsafe_set(
        i,
        Float::reinterpret_from_uint(bfloat_bits(src.unsafe_get(a.offset + i))),
      )
    }
  } else if !(a.contiguous && native_round_half(x, out, a.offset, a.len)) {
    for i in 0..<a.len {
      let v = x[a.position(i)].to_double()
      out[i] = Float::from_double(kind.unpack(kind.pack(v)))
    }
  }
  dense(Singles(out), a.shape).with_parent(self, g => g)
}
