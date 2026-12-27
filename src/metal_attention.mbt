///|
/// Recognize a private softmax(Q K^T * scale) V. A requested score,
/// probability, or backward edge keeps both matrix products explicit.
fn Plan::attention_step(self : Plan, id : Int32, output : GemmShape) -> Step? {
  guard !output.ta && !output.tb else { return None }
  let node = self.nodes[id]
  let prob = node.args[0]
  guard self.uses[prob] == 1 && self.nodes[prob].op is Softmax(Probabilities) else {
    return None
  }
  let scaled = self.nodes[prob].args[0]
  guard self.uses[scaled] == 1 && self.nodes[scaled].op is Map(Scalar(Scale(_))) else {
    return None
  }
  let dot = self.nodes[scaled].args[0]
  guard self.uses[dot] == 1 && self.nodes[dot].op is Matmul(product_dims) else {
    return None
  }
  let { m, n, k, ta, tb, batch, .. } = product_dims
  // A group reloads K and V for each query. For many queries MPS tiles
  // across rows more effectively. Bound the score tile to 8 KiB.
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
  let q = self.nodes[dot].args[0]
  let key = self.nodes[dot].args[1]
  let value = node.args[1]
  let args = [q, key, value]
  for arg in args {
    guard !(self.nodes[arg].op is Pack(_)) else { return None }
    let shape = self.nodes[arg].shape
    guard shape.length() == batch.length() + 2 &&
      shape[:batch.length()] == batch[:] else {
      return None
    }
  }
  Some({
    result: id,
    root: dot,
    body: [dot, scaled, prob, id],
    args,
    partitions: 1,
  })
}

///|
/// One workgroup owns a query. Keep max-shifted probabilities on chip
/// until their last use. Each SIMD group computes one key at a time.
fn Step::attention_shader(self : Step, plan : Plan, dims : GemmShape) -> Shader {
  guard plan.nodes[self.body[1]].op is Map(Scalar(Scale(scale))) else {
    abort("invalid attention group")
  }
  let { m, n, k, batch, .. } = dims
  let threads = if n >= 512 { 512 } else { 256 }
  let stripes = threads / (k / 4)
  // Scores die before the cross-thread reduction. Share one aligned
  // workspace, including when instrumentation adds threadgroup storage.
  let workspace = threads.max((n + 3) / 4)
  let vector = if k == 32 {
    "float"
  } else if k == 64 {
    "float2"
  } else {
    "float4"
  }
  let mul = if k == 32 {
    "q[h] * key[j * 32 + h]"
  } else {
    "dot(q[h], key[j * 32 + h])"
  }
  let source =
    $|\{METAL_PRELUDE}
    $|\{metal_collective(threads, true)}
    $|\{metal_collective(threads, false)}
    $|kernel void tensail(\{metal_arguments(3)}, uint row [[threadgroup_position_in_grid]],
    $|    uint tid [[thread_index_in_threadgroup]], uint lanes [[threads_per_simdgroup]]) {
    $|    uint base = (row / \{m}u) * \{n * k}u;
    $|    threadgroup float4 sums[\{workspace}];
    $|    threadgroup float *scores = (threadgroup float *)sums;
    $|    threadgroup float partial[\{threads}];
    $|    device const \{vector} *q = (device const \{vector} *)(a0 + row * \{k}u);
    $|    device const \{vector} *key = (device const \{vector} *)(a1 + base);
    $|    float peak = -INFINITY;
    $|    for (uint j = tid / lanes; j < \{n}u; j += \{threads}u / lanes) {
    $|        float v = 0.0f;
    $|        for (uint h = tid % lanes; h < 32; h += lanes) v += \{mul};
    $|        float score = simd_sum(v) * \{metal_literal(scale)};
    $|        if (tid % lanes == 0) scores[j] = score;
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
    $|    float inv = 1.0f / block_sum(mass, tid, lanes, partial);
    $|    uint d = tid % \{k/4}u;
    $|    float4 acc = 0.0f;
    $|    device const float4* values = (device const float4*)(a2 + base);
    $|    for (uint j = tid / \{k/4}u; j < \{n}u; j += \{stripes}u)
    $|        acc = fma(scores[j] * inv, values[j * \{k/4}u + d], acc);
    $|    // All SIMD groups must finish reading scores before repurposing them.
    $|    threadgroup_barrier(mem_flags::mem_threadgroup);
    $|    sums[tid] = acc;
    $|    threadgroup_barrier(mem_flags::mem_threadgroup);
    $|    if (tid < \{k/4}u) {
    $|        float4 y = 0.0f;
    $|        for (uint j = tid; j < \{threads}u; j += \{k/4}u) y += sums[j];
    $|        ((device float4*)out)[row * \{k/4}u + tid] = y;
    $|    }
    $|}
  { source, groups: product(batch) * m, threads, }
}
