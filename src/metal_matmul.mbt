///|
/// MPS handles equally sized dense batches. A shared right operand also
/// admits a single taller multiplication, as in eager Tensor::matmul.
fn Step::mps_shape(
  self : Step,
  plan : Plan,
  dims : GemmShape,
) -> (Int32, Int32)? {
  if dims.k == 0 {
    return None
  }
  let a = plan.nodes[self.args[0]].shape
  let b = plan.nodes[self.args[1]].shape
  let lhs = product(a[:(a.length() - 2).max(0)])
  let rhs = product(b[:(b.length() - 2).max(0)])
  let count = product(dims.batch)
  if lhs == count && rhs == count {
    Some((dims.m, count))
  } else if !dims.ta && rhs == 1 {
    Some((dims.m * count, 1))
  } else {
    None
  }
}

///|
/// A product with independently broadcast batch axes cannot be represented
/// by one common MPS batch stride. Use one tiled dispatch, without packing
/// repeated copies of either operand or encoding a command per matrix.
fn Step::batch_shader(
  self : Step,
  plan : Plan,
  dims : GemmShape,
  size : Int32,
) -> Shader {
  let { m, n, k, batch, .. } = dims
  if k == 0 {
    return self.fill_shader(size, "0.0f")
  }
  fn base(id : Int32) -> String {
    let shape = plan.nodes[id].shape
    metal_index(shape[:(shape.length() - 2).max(0)], batch, "batch")
  }
  let a = base(self.args[0])
  let b = base(self.args[1])
  let lhs = if dims.ta { "p * \{m}u + row" } else { "row * \{k}u + p" }
  let rhs = if dims.tb { "col * \{k}u + q" } else { "q * \{n}u + col" }
  let (ah, load_a) = plan.nodes[self.args[0]].op
    .operand_type()
    .metal_operand(0, "startA + \{lhs}")
  let (bh, load_b) = plan.nodes[self.args[1]].op
    .operand_type()
    .metal_operand(1, "startB + \{rhs}")
  let across = (n - 1) / 16 + 1
  let down = (m - 1) / 16 + 1
  let tiles = across * down
  let source =
    $|\{METAL_PRELUDE}
    $|kernel void tensail(\{ah}, \{bh}, device float *out [[buffer(2)]], uint group [[threadgroup_position_in_grid]],
    $|    uint tid [[thread_index_in_threadgroup]]) {
    $|    uint batch = group / \{tiles}u, tile = group % \{tiles}u;
    $|    uint x = tid % 16, y = tid / 16;
    $|    uint row = tile / \{across}u * 16 + y, col = tile % \{across}u * 16 + x;
    $|    uint startA = (\{a}) * \{m * k}u, startB = (\{b}) * \{k * n}u;
    $|    threadgroup float left[16][16], right[16][16];
    $|    float sum = 0.0f;
    $|    for (uint t = 0; t < \{k}u; t += 16) {
    $|        uint p = t + x, q = t + y;
    $|        left[y][x] = row < \{m}u && p < \{k}u ? \{load_a} : 0.0f;
    $|        right[y][x] = col < \{n}u && q < \{k}u ? \{load_b} : 0.0f;
    $|        threadgroup_barrier(mem_flags::mem_threadgroup);
    $|        for (uint j = 0; j < 16; ++j) sum = fma(left[y][j], right[j][x], sum);
    $|        threadgroup_barrier(mem_flags::mem_threadgroup);
    $|    }
    $|    if (row < \{m}u && col < \{n}u)
    $|        out[(batch * \{m}u + row) * \{n}u + col] = sum;
    $|}
  { source, groups: tiles * product(batch), threads: 256, }
}
