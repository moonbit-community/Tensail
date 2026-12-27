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
fn Plan::batch_index(self : Plan, id : Int32, batch : Array[Int32]) -> String {
  let shape = self.nodes[id].shape
  metal_index(shape[:(shape.length() - 2).max(0)], batch, "batch")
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
  let a = plan.batch_index(self.args[0], batch)
  let b = plan.batch_index(self.args[1], batch)
  let lhs = if dims.ta { "p * \{m}u + row" } else { "row * \{k}u + p" }
  let rhs = if dims.tb { "col * \{k}u + q" } else { "q * \{n}u + col" }
  let (ah, load_a) = plan
    .operand_type(self.args[0])
    .metal_operand(0, "startA + \{lhs}")
  let (bh, load_b) = plan
    .operand_type(self.args[1])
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

///|
/// One SIMD group computes a full output tile. Each 8x8 operand fragment
/// participates in four products before the next contraction slice.
fn Step::simd_product(
  self : Step,
  plan : Plan,
  dims : GemmShape,
  dtype : DType,
) -> Shader {
  let { m, n, k, batch, ta, tb, .. } = dims
  let a = plan.batch_index(self.args[0], batch)
  let b = plan.batch_index(self.args[1], batch)
  let storage = match dtype {
    F16 => "half"
    BF16 => "bfloat"
    F32 => "float"
    F64 => abort("Metal does not support Float64")
  }
  let lda = if ta { m } else { k }
  let ldb = if tb { k } else { n }
  let ia = if ta {
    "t * \{m}u + row + 8u * r"
  } else {
    "(row + 8u * r) * \{k}u + t"
  }
  let ib = if tb {
    "(col + 8u * c) * \{k}u + t"
  } else {
    "t * \{n}u + col + 8u * c"
  }
  let across = (n - 1) / 32 + 1
  let tiles = ((m - 1) / 32 + 1) * across
  // Shift the last window inward so every matrix load stays in bounds.
  // Only publish the suffix owned by the original tile. Specialize the
  // store at compile time so the compiler needs one path for all sums.
  let partial = m % 32 != 0 || n % 32 != 0
  let tail = if k % 8 == 0 { "false" } else { "t + 8u > \{k}u" }
  let last_a = if ta {
    "(t + p) * \{m}u + row + lane"
  } else {
    "(row + lane) * \{k}u + t + p"
  }
  let last_b = if tb {
    "(col + lane) * \{k}u + t + p"
  } else {
    "(t + p) * \{n}u + col + lane"
  }
  let source =
    $|\{METAL_PRELUDE}
    $|#include <metal_simdgroup_matrix>
    $|kernel void tensail(device const \{storage} *a [[buffer(0)]],
    $|    device const \{storage} *b [[buffer(1)]], device float *out [[buffer(2)]],
    $|    uint group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    $|    uint batch = group / \{tiles}u, tile = group % \{tiles}u;
    $|    uint firstRow = tile / \{across}u * 32u, firstCol = tile % \{across}u * 32u;
    $|    uint row = min(firstRow, \{m - 32}u), col = min(firstCol, \{n - 32}u);
    $|    uint startA = (\{a}) * \{m * k}u, startB = (\{b}) * \{k * n}u;
    $|    threadgroup \{storage} left[32 * 8], right[8 * 32];
    $|    threadgroup float scratch[32 * 32];
    $|    simdgroup_float8x8 sum[4][4];
    $|    for (uint r = 0; r < 4; ++r)
    $|        for (uint c = 0; c < 4; ++c)
    $|            sum[r][c] = make_filled_simdgroup_matrix<float,8,8>(0.0f);
    $|    for (uint t = 0; t < \{k}u; t += 8) {
    $|        simdgroup_matrix<\{storage},8,8> x[4], y[4];
    $|        if (\{tail}) {
    $|            for (uint p = 0; p < 8; ++p) {
    $|                left[lane * 8 + p] = t + p < \{k}u
    $|                    ? a[startA + \{last_a}] : \{storage}(0);
    $|                right[p * 32 + lane] = t + p < \{k}u
    $|                    ? b[startB + \{last_b}] : \{storage}(0);
    $|            }
    $|            simdgroup_barrier(mem_flags::mem_threadgroup);
    $|            for (uint r = 0; r < 4; ++r)
    $|                simdgroup_load(x[r], left + r * 64, 8);
    $|            for (uint c = 0; c < 4; ++c)
    $|                simdgroup_load(y[c], right + c * 8, 32);
    $|        } else {
    $|            for (uint r = 0; r < 4; ++r)
    $|                simdgroup_load(x[r], a + startA + (\{ia}), \{lda}, ulong2(0), \{ta});
    $|            for (uint c = 0; c < 4; ++c)
    $|                simdgroup_load(y[c], b + startB + (\{ib}), \{ldb}, ulong2(0), \{tb});
    $|        }
    $|        for (uint r = 0; r < 4; ++r)
    $|            for (uint c = 0; c < 4; ++c)
    $|                simdgroup_multiply_accumulate(sum[r][c], x[r], y[c], sum[r][c]);
    $|    }
    $|    for (uint r = 0; r < 4; ++r)
    $|        for (uint c = 0; c < 4; ++c) {
    $|            uint index = (batch * \{m}u + row + 8u * r) * \{n}u + col + 8u * c;
    $|            if (\{partial}) simdgroup_store(sum[r][c], scratch + 256 * r + 8 * c, 32);
    $|            else simdgroup_store(sum[r][c], out + index, \{n});
    $|        }
    $|    if (\{partial}) {
    $|        simdgroup_barrier(mem_flags::mem_threadgroup);
    $|        if (col + lane >= firstCol)
    $|            for (uint i = firstRow - row; i < 32; ++i)
    $|                out[(batch * \{m}u + row + i) * \{n}u + col + lane] = scratch[i * 32 + lane];
    $|    }
    $|}
  { source, groups: tiles * product(batch), threads: 32, }
}
