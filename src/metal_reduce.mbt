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
  let answer = if mean { "total / float(\{width}u)" } else { "total" }
  self.row_shader(plan, rows, width, (params, threads) => {
    let source =
      $|uint base = (row / \{stride}u) * \{width}u * \{stride}u + row % \{stride}u;
      $|float value = 0.0f;
      $|for (uint j = tid; j < \{width}u; j += \{threads}u)
      $|    value += load_at(base + j * \{stride}u, \{params});
      $|float total = block_sum(value, tid, lanes, partial);
      $|if (tid == 0) out[row] = \{answer};
    source
  })
}

///|
/// Store a bounded number of logits per thread. Wider rows are re-read
/// instead of reserving unbounded thread-local memory.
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
    let (storage, save, read) = if chunks <= 16 {
      (
        "float values[\{chunks}];",
        "values[j / \{threads}u] = v;",
        "values[j / \{threads}u]",
      )
    } else {
      ("", "", "load_at(base + j, \{params})")
    }
    let (normalizer, answer) = if log {
      ("log(total)", "shifted - normalizer")
    } else {
      ("1.0f / total", "exp(shifted) * normalizer")
    }
    let source =
      $|uint base = row * \{width}u;
      $|\{storage}
      $|float peak = -INFINITY;
      $|for (uint j = tid; j < \{width}u; j += \{threads}u) {
      $|    float v = load_at(base + j, \{params});
      $|    \{save}
      $|    peak = max(peak, v);
      $|}
      $|peak = block_max(peak, tid, lanes, partial);
      $|float anchor = isinf(peak) ? 0.0f : peak;
      $|float acc = 0.0f;
      $|for (uint j = tid; j < \{width}u; j += \{threads}u)
      $|    acc += exp(\{read} - anchor);
      $|float total = block_sum(acc, tid, lanes, partial);
      $|float normalizer = \{normalizer};
      $|for (uint j = tid; j < \{width}u; j += \{threads}u) {
      $|    float shifted = \{read} - anchor;
      $|    out[base + j] = \{answer};
      $|}
    source
  })
}
