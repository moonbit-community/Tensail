///|
/// First reduce within each SIMD group. Only one partial per SIMD group
/// crosses threadgroup memory. The second barrier prevents the next
/// reduction in a softmax from overwriting partials still being read.
fn metal_collective(threads : Int32, maximum : Bool) -> String {
  let (name, identity, combine) = if maximum {
    ("max", "-INFINITY", "max(v, partial[j])")
  } else {
    ("sum", "0.0f", "v + partial[j]")
  }
  let source =
    $|inline float block_\{name}(float x, uint tid, uint lanes, threadgroup float *partial) {
    $|    if (lanes >= \{threads}u) return simd_\{name}(x);
    $|    uint lane = tid % lanes;
    $|    float reduced = simd_\{name}(x);
    $|    if (lane == 0) partial[tid / lanes] = reduced;
    $|    threadgroup_barrier(mem_flags::mem_threadgroup);
    $|    float v = \{identity};
    $|    for (uint j = lane; j < (\{threads}u + lanes - 1) / lanes; j += lanes)
    $|        v = \{combine};
    $|    float total = simd_\{name}(v);
    $|    threadgroup_barrier(mem_flags::mem_threadgroup);
    $|    return total;
    $|}
  source
}

///|
fn Step::row_shader(
  self : Step,
  plan : Plan,
  rows : Int32,
  width : Int32,
  body : (String, Int32) -> String,
) -> Shader {
  let threads = if width <= 64 { 32 } else if width <= 256 { 64 } else { 256 }
  let input = plan.nodes[self.result].args[0]
  let (head, params) = self.load_function(plan, input)
  let args = metal_arguments(self.args.length())
  let source =
    $|\{head}
    $|\{metal_collective(threads, false)}
    $|\{metal_collective(threads, true)}
    $|kernel void tensail(\{args}, uint row [[threadgroup_position_in_grid]],
    $|    uint tid [[thread_index_in_threadgroup]], uint lanes [[threads_per_simdgroup]]) {
    $|    threadgroup float partial[\{threads}];
    $|    \{body(params, threads)}
    $|}
  { source, groups: rows, threads, }
}

///|
fn Step::sum_shader(
  self : Step,
  plan : Plan,
  rows : Int32,
  axis : Int32?,
  mean : Bool,
) -> Shader raise TensorError {
  let shape = plan.nodes[plan.nodes[self.result].args[0]].shape
  let (width, stride) = match axis {
    None => (product(shape), 1)
    Some(d) => {
      let i = axis_index(d, shape.length())
      (shape[i], product(shape[i + 1:]))
    }
  }
  if width == 0 {
    return self.fill_shader(rows, if mean { "NAN" } else { "0.0f" })
  }
  let parts = self.partitions
  let answer = if mean && parts == 1 {
    "total / float(\{width}u)"
  } else {
    "total"
  }
  self.row_shader(plan, rows * parts, width, (params, threads) => {
    let source =
      $|uint output_id = row / \{parts}u;
      $|uint base = (output_id / \{stride}u) * \{width}u * \{stride}u + output_id % \{stride}u;
      $|float value = 0.0f;
      $|for (uint j = tid + (row % \{parts}u) * \{threads}u; j < \{width}u; j += \{threads * parts}u)
      $|    value += load_at(base + j * \{stride}u, \{params});
      $|float total = block_sum(value, tid, lanes, partial);
      $|if (tid == 0) out[row] = \{answer};
    source
  })
}

///|
/// Store a bounded number of logits per thread. Wider rows spill to
/// the output. Compute each exponential only once.
fn Step::softmax_shader(
  self : Step,
  plan : Plan,
  size : Int32,
  log : Bool,
) -> Shader {
  let shape = plan.nodes[self.result].shape
  let width = if shape.is_empty() { 1 } else { shape[shape.length() - 1] }
  self.row_shader(plan, size / width, width, (params, threads) => {
    let chunks = (width - 1) / threads + 1
    let (storage, value) = if chunks <= 16 {
      ("float values[\{chunks}];", "values[j / \{threads}u]")
    } else {
      // Each thread reads back exactly the values it wrote. Reuse the
      // unpublished output for long rows without recomputing a fused map.
      ("", "out[base + j]")
    }
    let (save, normalizer, answer) = if log {
      ("shifted", "log(total)", "\{value} - normalizer")
    } else {
      ("weight", "1.0f / total", "\{value} * normalizer")
    }
    let source =
      $|uint base = row * \{width}u;
      $|\{storage}
      $|float peak = -INFINITY;
      $|for (uint j = tid; j < \{width}u; j += \{threads}u) {
      $|    float v = load_at(base + j, \{params});
      $|    \{value} = v;
      $|    peak = max(peak, v);
      $|}
      $|peak = block_max(peak, tid, lanes, partial);
      $|float anchor = isinf(peak) ? 0.0f : peak;
      $|float acc = 0.0f;
      $|for (uint j = tid; j < \{width}u; j += \{threads}u) {
      $|    float shifted = \{value} - anchor;
      $|    float weight = exp(shifted);
      $|    \{value} = \{save};
      $|    acc += weight;
      $|}
      $|float total = block_sum(acc, tid, lanes, partial);
      $|float normalizer = \{normalizer};
      $|for (uint j = tid; j < \{width}u; j += \{threads}u) {
      $|    out[base + j] = \{answer};
      $|}
    source
  })
}

///|
/// Consecutive wide reductions share one bounded workspace. The final
/// division uses the original length even when partitions are uneven.
fn Step::merge_shader(self : Step, plan : Plan, rows : Int32) -> Shader {
  let node = plan.nodes[self.result]
  let width = product(plan.nodes[node.args[0]].shape) / rows
  let answer = if node.op is Sum(mean=true, ..) {
    "total / float(\{width}u)"
  } else {
    "total"
  }
  let count = self.partitions
  let threads = if count <= 64 { 32 } else { 256 }
  let source =
    $|\{METAL_PRELUDE}
    $|\{metal_collective(threads, false)}
    $|kernel void tensail(\{metal_arguments(1)}, uint row [[threadgroup_position_in_grid]],
    $|    uint tid [[thread_index_in_threadgroup]], uint lanes [[threads_per_simdgroup]]) {
    $|    threadgroup float partial[\{threads}];
    $|    float x = 0.0f;
    $|    for (uint i = tid; i < \{count}u; i += \{threads}u) x += a0[row * \{count}u + i];
    $|    float total = block_sum(x, tid, lanes, partial);
    $|    if (tid == 0) out[row] = \{answer};
    $|}
  { source, groups: rows, threads, }
}
