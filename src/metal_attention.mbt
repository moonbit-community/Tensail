///|
fn Plan::before_pack(self : Plan, id : Int32) -> Int32 {
  let node = self.nodes[id]
  if node.op is Pack(_) {
    node.args[0]
  } else {
    id
  }
}

///|
/// Recognize softmax(Q K^T) V, including optional scales and casts.
/// Keep both products explicit if their intermediates still have readers.
fn Plan::attention_step(self : Plan, id : Int32, output : GemmShape) -> Step? {
  guard !output.ta && !output.tb else { return None }
  let node = self.nodes[id]
  let operand = node.args[0]
  let prob = self.before_pack(operand)
  guard self.nodes[prob].op is Softmax(Probabilities | Causal(_)) else {
    return None
  }
  let scaled = self.nodes[prob].args[0]
  let dot = if self.nodes[scaled].op is Map(Scalar(Scale(_))) {
    self.nodes[scaled].args[0]
  } else {
    scaled
  }
  guard self.nodes[dot].op is Matmul(product_dims) else { return None }
  let body = [dot]
  if dot != scaled {
    body.push(scaled)
  }
  body.push(prob)
  if prob != operand {
    body.push(operand)
  }
  for op in body {
    guard self.uses[op] == 1 else { return None }
  }
  body.push(id)
  let { m, n, k, ta, tb, batch, .. } = product_dims
  // A group reloads K and V for each query. Larger blocks benefit from
  // tiling across queries. Bound the score tile to 8 KiB.
  guard !ta &&
    tb &&
    n > 0 &&
    n <= 2048 &&
    (k == 32 || k == 64 || k == 128) &&
    output.n == k &&
    m > 0 &&
    m <= 8 &&
    product(batch) * m <= 64 else {
    return None
  }
  // nn scales Q before the product, and thus before any operand cast.
  // Leave shared values and direct prepacked bindings outside the group.
  let query = self.nodes[dot].args[0]
  let pre = self.before_pack(query)
  let q = if self.nodes[pre].op is Map(Scalar(Scale(_))) &&
    self.uses[pre] == 1 &&
    self.uses[query] == 1 {
    body.push(pre)
    if query != pre {
      body.push(query)
    }
    self.nodes[pre].args[0]
  } else {
    query
  }
  let key = self.nodes[dot].args[1]
  let value = node.args[1]
  let args = [q, key, value]
  for arg in args {
    let shape = self.nodes[arg].shape
    guard shape.length() == batch.length() + 2 &&
      shape[:batch.length()] == batch[:] else {
      return None
    }
  }
  Some({ result: id, root: dot, body, args, partitions: 1, })
}

///|
/// One workgroup owns a query. Keep max-shifted probabilities on chip
/// until their last use. Match the standalone kernel's dot order and
/// softmax reduction tree before rounding the probabilities.
fn Step::attention_shader(self : Step, plan : Plan, dims : GemmShape) -> Shader {
  let operand = plan.nodes[self.result].args[0]
  let prob = plan.nodes[plan.before_pack(operand)]
  guard prob.op is Softmax(kind) else { abort("invalid attention group") }
  let score = if plan.nodes[prob.args[0]].op is Map(Scalar(Scale(scale))) {
    "v * \{metal_literal(scale)}"
  } else {
    "v"
  }
  let score = kind.metal_score(prob.shape, score)
  let weight = plan.operand_type(operand).metal_rounded("scores[j] * inv")
  let { m, n, k, batch, .. } = dims
  let threads = row_threads(n)
  let stripes = threads / (k / 4)
  // Scores die before the cross-thread reduction. Share one aligned
  // workspace, including when instrumentation adds threadgroup storage.
  let workspace = threads.max((n + 3) / 4)
  let (qh, q) = plan
    .operand_type(self.args[0])
    .metal_operand(0, "row * \{k}u + h")
  let (kh, key) = plan
    .operand_type(self.args[1])
    .metal_operand(1, "(base + j) * \{k/4}u + h", width=4)
  let (vh, value) = plan
    .operand_type(self.args[2])
    .metal_operand(2, "(base + j) * \{k/4}u + d", width=4)
  let query = plan.nodes[self.root].args[0]
  let q = if query != self.args[0] &&
    plan.nodes[plan.before_pack(query)].op is Map(Scalar(Scale(factor))) {
    plan.operand_type(query).metal_rounded("(\{q} * \{metal_literal(factor)})")
  } else {
    q
  }
  let source =
    $|\{METAL_PRELUDE}
    $|\{metal_collective(threads, true)}
    $|\{metal_collective(threads, false)}
    $|\{METAL_BFLOAT}
    $|kernel void tensail(\{qh}, \{kh}, \{vh}, device float4 *out [[buffer(3)]],
    $|    uint row [[threadgroup_position_in_grid]],
    $|    uint tid [[thread_index_in_threadgroup]], uint lanes [[threads_per_simdgroup]]) {
    $|    uint base = (row / \{m}u) * \{n}u;
    $|    threadgroup float4 sums[\{workspace}];
    $|    threadgroup float *scores = (threadgroup float *)sums;
    $|    threadgroup float partial[\{threads}];
    $|    threadgroup float query[\{k}];
    $|    for (uint h = tid; h < \{k}u; h += \{threads}u) query[h] = \{q};
    $|    threadgroup_barrier(mem_flags::mem_threadgroup);
    $|    float peak = -INFINITY;
    $|    for (uint j = tid; j < \{n}u; j += \{threads}u) {
    $|        float v = 0.0f;
    $|        for (uint h = 0; h < \{k/4}u; ++h) {
    $|            float4 key = \{key};
    $|            for (uint c = 0; c < 4; ++c) v = fma(query[h * 4 + c], key[c], v);
    $|        }
    $|        float score = \{score};
    $|        scores[j] = score;
    $|        peak = max(peak, score);
    $|    }
    $|    peak = block_max(peak, tid, lanes, partial);
    $|    float anchor = isinf(peak) ? 0.0f : peak;
    $|    float mass = 0.0f; // Sum once for all output channels.
    $|    for (uint j = tid; j < \{n}u; j += \{threads}u) {
    $|        float w = exp(scores[j] - anchor);
    $|        scores[j] = w;
    $|        mass += w;
    $|    }
    $|    float total = block_sum(mass, tid, lanes, partial);
    $|    float inv = \{kind.metal_inverse()};
    $|    // A single SIMD group bypasses the shared-memory block reduction.
    $|    if (lanes >= \{threads}u) threadgroup_barrier(mem_flags::mem_threadgroup);
    $|    uint d = tid % \{k/4}u;
    $|    float4 acc = 0.0f;
    $|    for (uint j = tid / \{k/4}u; j < \{n}u; j += \{stripes}u)
    $|        acc = fma(\{weight}, \{value}, acc);
    $|    // All SIMD groups must finish reading scores before repurposing them.
    $|    threadgroup_barrier(mem_flags::mem_threadgroup);
    $|    sums[tid] = acc;
    $|    threadgroup_barrier(mem_flags::mem_threadgroup);
    $|    if (tid < \{k/4}u) {
    $|        float4 y = 0.0f;
    $|        for (uint j = tid; j < \{threads}u; j += \{k/4}u) y += sums[j];
    $|        out[row * \{k/4}u + tid] = y;
    $|    }
    $|}
  { source, groups: product(batch) * m, threads, }
}
