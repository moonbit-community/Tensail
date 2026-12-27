///|
/// Only chains with one private accumulator can reuse the destination.
/// Collective operations, branches, shape changes and saved outputs stop
/// the run. Tracked plans use eager operations to preserve gradient edges.
fn Operation::tileable(self : Operation) -> Bool {
  match self {
    Map(Scalar(_)) | Zip(_) => true
    _ => false
  }
}

///|
fn Plan::chain_end(self : Plan, first : Int32) -> Int32 {
  let node = self.nodes[first]
  if !node.op.tileable() || product(node.shape) < 512 {
    return first
  }
  let mut last = first
  while last + 1 < self.nodes.length() && self.uses[last] == 1 {
    let next = self.nodes[last + 1]
    if !next.op.tileable() || next.args[0] != last || next.shape != node.shape {
      break
    }
    last += 1
  }
  last
}

///|
priv enum TileOp[T] {
  Unary(ScalarOp)
  BinaryMap(Binary, FixedArray[T], Layout, Int32)
}

///|
fn[T : Real] evaluate_tiles(
  body : ArrayView[Instruction],
  values : Array[Tensor?],
  data : (Tensor) -> FixedArray[T],
) -> FixedArray[T] raise TensorError {
  let shape = body[0].shape
  let x = values[body[0].args[0]].unwrap()
  let left = x.layout.expand(shape)
  let (extent, stride) = left.run()
  let mut span = extent
  let ops : Array[TileOp[T]] = []
  for node in body {
    match node.op {
      Map(Scalar(op)) => ops.push(Unary(op))
      Zip(op) => {
        let other = values[node.args[1]].unwrap()
        let right = other.layout.expand(shape)
        let (block, step) = right.run()
        span = span.min(block)
        ops.push(BinaryMap(op, data(other), right, step))
      }
      _ => abort("non-elementwise operation in tile")
    }
  }
  let n = left.len
  let out = T::unsafe_output(n)
  let input = data(x).mut_view()
  let result = out.mut_view()
  let tile = span.min(CPU_TILE_ELEMENTS)
  let scratch = T::unsafe_output(tile).mut_view()
  // All runs cover suffixes of the same shape. The shortest run divides
  // every other one. Finish a cache-sized tile before moving to the next.
  for base = 0; base < n; base = base + span {
    let stop = base + span
    let mut i = base
    while i < stop {
      let count = (stop - i).min(tile)
      let mut src = input
      let mut index = left.position(i)
      let mut step = stride
      for j, op in ops {
        // Keep inputs disjoint from the writer, including for unary operations.
        // Choose the initial side so the final tile lands in the output.
        let publish = (ops.length() - j) % 2 == 1
        let dest = if publish { result } else { scratch }
        let offset = if publish { i } else { 0 }
        match op {
          Unary(unary) =>
            scalar_span(unary, src, index, step, dest, offset, count)
          BinaryMap(binary, y, right, sy) =>
            zip_span(
              binary,
              src,
              index,
              step,
              y.mut_view(),
              right.position(i),
              sy,
              dest,
              offset,
              count,
            )
        }
        src = dest
        index = offset
        step = 1
      }
      i += count
    }
  }
  out
}

///|
fn run_chain(
  body : ArrayView[Instruction],
  values : Array[Tensor?],
  dtype : DType,
) -> Tensor raise TensorError {
  let out = match dtype {
    F32 =>
      Singles(
        evaluate_tiles(body, values, t => {
          guard t.buf is Singles(data) else { abort("expected Float32") }
          data
        }),
      )
    F64 =>
      Doubles(
        evaluate_tiles(body, values, t => {
          guard t.buf is Doubles(data) else { abort("expected Float64") }
          data
        }),
      )
    F16 | BF16 => abort("compact chains use individual rounded operations")
  }
  dense(out, body[0].shape)
}
