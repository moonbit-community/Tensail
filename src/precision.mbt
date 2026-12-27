///|
/// Only an input of a matrix product may be packed. Public values, bias,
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
/// Round operands of every matrix product in the plan. Accumulation and
/// outputs remain Float32. Apply after with_gradients to autocast the
/// backward products too. Reapplying replaces the previous packing policy.
pub fn Plan::autocast(self : Plan, dtype : DType) -> Plan raise TensorError {
  self.with_precision(operand_kind(dtype))
}

///|
fn Plan::with_precision(self : Plan, kind : Half) -> Plan raise TensorError {
  let graph = Graph()
  let values = Array::makei(self.input_count, i => {
    graph.input(self.nodes[i].shape)
  })
  let packed : Map[Int32, Expr] = Map([])
  fn operand(x : Expr) -> Expr {
    if packed.get(x.id) is Some(p) {
      return p
    }
    let p = x.pack(kind)
    packed[x.id] = p
    p
  }
  for i in self.input_count..<self.nodes.length() {
    let node = self.nodes[i]
    if node.op is Pack(_) {
      values.push(values[node.args[0]])
      continue
    }
    let args = node.args.map(id => {
      let x = values[id]
      if node.op is Matmul(_) {
        operand(x).id
      } else {
        x.id
      }
    })
    values.push(graph.record(node.op, args, node.shape))
  }
  graph.compile(self.outputs.map(id => values[id]))
}

///|
/// Independent cache with the same shape contract and builder.
pub fn DynamicPlan::autocast(
  self : DynamicPlan,
  dtype : DType,
) -> DynamicPlan raise TensorError {
  let kind = operand_kind(dtype)
  let build = self.build
  DynamicPlan::create(self.spec, self.capacity, (shapes, samples) => {
    build(shapes, samples).with_precision(kind)
  })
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
