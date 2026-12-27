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
fn row_threads(width : Int32) -> Int32 {
  if width <= 64 {
    32
  } else if width <= 256 {
    64
  } else {
    256
  }
}

///|
fn Step::row_shader(
  self : Step,
  plan : Plan,
  rows : Int32,
  width : Int32,
  body : (String, Int32) -> String,
  overwrite? : Int32,
) -> Shader {
  let threads = row_threads(width)
  let input = plan.nodes[self.root].args[0]
  let (head, params, args) = self.load_function(plan, input, overwrite?)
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
  axes : Array[Int32],
  mean : Bool,
) -> Shader raise TensorError {
  let shape = plan.nodes[plan.nodes[self.result].args[0]].shape
  let r = reduction(Layout::dense(shape), axes)
  let width = r.inner.len
  if width == 0 {
    return self.fill_shader(rows, if mean { "NAN" } else { "0.0f" })
  }
  let parts = self.partitions
  let answer = if mean && parts == 1 {
    "total / float(\{width}u)"
  } else {
    "total"
  }
  let (block, stride) = r.inner.run()
  if block == width && stride >= 8 && width >= 32 {
    return self.column_shader(plan, rows, width, stride, answer)
  }
  // Consecutive reduced dimensions have a single stride. For separated
  // dimensions compute both offsets from the same layouts as the host.
  let (base, offset) = if block == width {
    (
      "(output_id / \{stride}u) * \{width}u * \{stride}u + output_id % \{stride}u",
      "j * \{stride}u",
    )
  } else {
    (r.outer.metal_position("output_id"), r.inner.metal_position("j"))
  }
  self.row_shader(plan, rows * parts, width, (params, threads) => {
    let source =
      $|uint output_id = row / \{parts}u;
      $|uint base = \{base};
      $|float value = 0.0f;
      $|for (uint j = tid + (row % \{parts}u) * \{threads}u; j < \{width}u; j += \{threads * parts}u)
      $|    value += load_at(base + \{offset}\{params});
      $|float total = block_sum(value, tid, lanes, partial);
      $|if (tid == 0) out[row] = \{answer};
    source
  })
}

///|
/// Across a non-final axis, adjacent lanes should read neighboring columns.
/// Accumulate a 32 × 8 tile, then reduce its columns in threadgroup memory.
fn Step::column_shader(
  self : Step,
  plan : Plan,
  rows : Int32,
  width : Int32,
  stride : Int32,
  answer : String,
) -> Shader {
  let (head, params, args) = self.load_function(
    plan,
    plan.nodes[self.result].args[0],
  )
  let tiles = (stride - 1) / 8 + 1
  let parts = self.partitions
  let source =
    $|\{head}
    $|kernel void tensail(\{args}, uint group [[threadgroup_position_in_grid]],
    $|    uint tid [[thread_index_in_threadgroup]]) {
    $|    uint tile = group / \{parts}u, split = group % \{parts}u;
    $|    uint batch = tile / \{tiles}u;
    $|    uint col = (tile % \{tiles}u) * 8 + tid % 8;
    $|    uint base = batch * \{width}u * \{stride}u + col;
    $|    float value = 0.0f;
    $|    if (col < \{stride}u) {
    $|        for (uint j = tid / 8 + split * 32; j < \{width}u; j += \{32 * parts}u)
    $|            value += load_at(base + j * \{stride}u\{params});
    $|    }
    $|    threadgroup float partial[256];
    $|    partial[tid] = value;
    $|    threadgroup_barrier(mem_flags::mem_threadgroup);
    $|    if (tid < 8 && col < \{stride}u) {
    $|        float total = 0.0f;
    $|        for (uint j = tid; j < 256; j += 8) total += partial[j];
    $|        out[(batch * \{stride}u + col) * \{parts}u + split] = \{answer};
    $|    }
    $|}
  { source, groups: rows / stride * tiles * parts, threads: 256, }
}

///|
/// Each thread owns the same columns throughout a row. If its working set
/// is too large for registers, it can spill into the unpublished output.
fn row_storage(width : Int32, threads : Int32) -> (String, String) {
  let chunks = (width - 1) / threads + 1
  if chunks <= 16 {
    ("float values[\{chunks}];", "values[j / \{threads}u]")
  } else {
    ("", "out[base + j]")
  }
}

///|
/// Compare as a difference so even the extreme diagonals cannot overflow.
fn Normalization::metal_score(
  self : Normalization,
  shape : Array[Int32],
  x : String,
) -> String {
  guard self is Causal(diagonal) else { return x }
  let queries = shape[shape.length() - 2]
  let d = "as_type<int>(\{diagonal.reinterpret_as_uint()}u)"
  "int(j) - int(row % \{queries}u) <= \{d} ? \{x} : -INFINITY"
}

///|
fn Normalization::metal_inverse(self : Normalization) -> String {
  if self is (Causal(_) | Masked) {
    "total == 0.0f ? 0.0f : 1.0f / total"
  } else {
    "1.0f / total"
  }
}

///|
/// Store a bounded number of logits per thread. Wider rows spill to
/// the output. Compute each exponential only once.
fn Step::softmax_shader(
  self : Step,
  plan : Plan,
  size : Int32,
  kind : Normalization,
  overwrite? : Int32,
) -> Shader {
  let shape = plan.nodes[self.result].shape
  let width = if shape.is_empty() { 1 } else { shape[shape.length() - 1] }
  self.row_shader(plan, size / width, width, overwrite?, (params, threads) => {
    let (storage, value) = row_storage(width, threads)
    let load = kind.metal_score(shape, "load_at(base + j\{params})")
    let (save, normalizer, answer) = if kind is LogProbabilities {
      ("shifted", "log(total)", "\{value} - normalizer")
    } else {
      ("weight", kind.metal_inverse(), "\{value} * normalizer")
    }
    let source =
      $|uint base = row * \{width}u;
      $|\{storage}
      $|float peak = -INFINITY;
      $|for (uint j = tid; j < \{width}u; j += \{threads}u) {
      $|    float v = \{load};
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
      $|    out[base + j] = finish_at(\{answer}, base + j\{params});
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

///|
/// Shift by a nearby sample before the mean to retain small residuals on
/// large offsets. A centered second moment avoids subtracting two nearly
/// equal squares. On overflow, repeat from the original values. Dividing
/// by 2^84 is exact for large inputs and bounds each centered difference
/// by 2^45. Summing its square over at most 2^31 values stays below 2^121.
fn Step::norm_shader(
  self : Step,
  plan : Plan,
  size : Int32,
  width : Int32,
  eps : Double,
  center : Bool,
  backward~ : Bool = false,
) -> Shader raise TensorError {
  let epsilon = Float::from_double(eps).to_double()
  guard epsilon > 0 && epsilon.is_finite() else {
    raise DeviceError("normalization epsilon is outside Float32 range")
  }
  self.row_shader(plan, size / width, width, (params, threads) => {
    let (storage, value) = row_storage(width, threads)
    let anchor = if center { "load_at(base\{params})" } else { "0.0f" }
    let mean = if center {
      "block_sum(sum, tid, lanes, partial) / float(\{width}u)"
    } else {
      "0.0f"
    }
    let store = if backward {
      let grad_mean = if center {
        "block_sum(dsum, tid, lanes, partial) / float(\{width}u)"
      } else {
        "0.0f"
      }
      let adjoint =
        $|float dsum = 0.0f, dot = 0.0f;
        $|for (uint j = tid; j < \{width}u; j += \{threads}u) {
        $|    float dy = a1[base + j];
        $|    float y = \{value} * inv;
        $|    \{value} = y;
        $|    dsum += dy;
        $|    dot += dy * y;
        $|}
        $|float offset = \{grad_mean};
        $|float proj = block_sum(dot, tid, lanes, partial) / float(\{width}u);
        $|for (uint j = tid; j < \{width}u; j += \{threads}u)
        $|    out[base + j] = (a1[base + j] - offset - \{value} * proj) * (inv / scale);
      adjoint
    } else {
      let forward =
        $|for (uint j = tid; j < \{width}u; j += \{threads}u)
        $|    out[base + j] = finish_at(\{value} * inv, base + j\{params});
      forward
    }
    let source =
      $|uint base = row * \{width}u;
      $|\{storage}
      $|float squares = 0.0f, scale = 1.0f;
      $|float eps = \{metal_literal(eps)};
      $|#pragma unroll
      $|for (uint pass = 0; pass < 2; ++pass) {
      $|    float factor = pass == 0 ? 1.0f : 0x1p-84f;
      $|    float anchor = \{anchor} * factor;
      $|    float sum = 0.0f;
      $|    for (uint j = tid; j < \{width}u; j += \{threads}u) {
      $|        float v = load_at(base + j\{params}) * factor - anchor;
      $|        \{value} = v;
      $|        sum += v;
      $|    }
      $|    float mean = \{mean};
      $|    float acc = 0.0f;
      $|    for (uint j = tid; j < \{width}u; j += \{threads}u) {
      $|        float d = \{value} - mean;
      $|        \{value} = d;
      $|        acc += d * d;
      $|    }
      $|    squares = block_sum(acc, tid, lanes, partial);
      $|    if (isfinite(squares) || pass == 1) break;
      $|    scale = 0x1p84f;
      $|    eps = (eps / scale) / scale;
      $|}
      $|float inv = precise::rsqrt(squares / float(\{width}u) + eps);
      $|\{store}
    source
  })
}
