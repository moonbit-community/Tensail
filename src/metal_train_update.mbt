///|
/// The public optimizer owns validation, parameter order and checkpoint I/O.
/// This descriptor only selects the arithmetic and slot layout.
#internal(optim, "Use Optimizer::metal")
pub(all) enum MetalRule {
  Momentum(momentum~ : Double, nesterov~ : Bool)
  Adaptive(beta1~ : Double, beta2~ : Double, eps~ : Double, decoupled~ : Bool)
}

///|
fn MetalRule::moments(self : MetalRule) -> Int32 {
  match self {
    Momentum(momentum~, ..) => if momentum == 0 { 0 } else { 1 }
    Adaptive(_) => 2
  }
}

///|
/// The first word doubles as the scalar seed of the next backward pass.
/// Counters stay uint across the ABI, including beyond Float32's exact
/// integer range. Only the first eight words are needed for a host report.
const TRAIN_CONTROL : String =
  #|struct Control {
  #|    float scale;
  #|    uint step, good;
  #|    float loss, peak, factor, clip;
  #|    atomic_uint errors;
  #|    float rate, correction, clipped_peak;
  #|    uint seed_lo, seed_hi, counter_lo, counter_hi;
  #|};

///|
const KEY_OFFSET : Int32 = 11

///|
const CONTROL_WORDS : Int32 = KEY_OFFSET + 4

///|
const TRAIN_OVERFLOW : UInt32 = 1U

///|
const TRAIN_BAD_GRAD : UInt32 = 2U

///|
const TRAIN_BAD_LOSS : UInt32 = 4U

///|
const TRAIN_BAD_UPDATE : UInt32 = 8U

///|
/// Compute 1 - beta^step without subtracting two nearby floats. Compose
/// complements by (1-a)(1-b) = 1 - (a + (1-a)b), doubling the exponent
/// on each iteration. The input is rounded *after* subtracting from one.
const ADAM_BIAS : String =
  #|inline float adam_bias(float delta, uint step) {
  #|    float value = 0;
  #|    while (step != 0) {
  #|        if (step & 1u) value += (1.0f - value) * delta;
  #|        delta += (1.0f - delta) * delta;
  #|        step >>= 1;
  #|    }
  #|    return value;
  #|}

///|
fn MetalRule::control_shader(
  self : MetalRule,
  chunks : Int32,
  interval : Int32,
  limit : Double?,
  stochastic : Bool,
) -> Shader {
  let advance = if stochastic { 1 } else { 0 }
  let threads = row_threads(chunks)
  let clip = match limit {
    None => "out.clip = 1.0f;"
    Some(v) => {
      let l = metal_literal(v)
      // Check the rounded norm before adding epsilon. Both a norm overflow
      // and a subnormal multiplier need clipping in units of the peak.
      (
        $|float norm = peak * factor;
        $|out.clip = min(1.0f, isinf(norm) ? 0.0f : \{l} / (norm + 1e-6f));
        $|if (out.clip < FLT_MIN && peak > 0) {
        $|    out.clip = 0;
        $|    out.clipped_peak = \{l} / (factor + 1e-6f / peak);
        $|}
      )
    }
  }
  let rates = match self {
    Momentum(_) => "out.rate = lr;"
    Adaptive(beta1~, beta2~, ..) =>
      (
        $|out.rate = lr / adam_bias(\{metal_literal(1 - beta1)}, out.step);
        $|out.correction = 1.0f / precise::sqrt(adam_bias(\{metal_literal(1 - beta2)}, out.step));
      )
  }
  let source =
    $|\{METAL_PRELUDE}
    $|\{TRAIN_CONTROL}
    $|\{ADAM_BIAS}
    $|\{metal_collective(threads, true)}
    $|\{metal_collective(threads, false)}
    $|kernel void tensail(device const float2 *parts [[buffer(0)]],
    $|    device const float &loss [[buffer(1)]], device Control &prev [[buffer(2)]],
    $|    device const float &lr [[buffer(3)]], device Control &out [[buffer(4)]],
    $|    uint tid [[thread_index_in_threadgroup]], uint lanes [[threads_per_simdgroup]]) {
    $|    threadgroup float partial[\{threads}];
    $|    float peak = 0;
    $|    for (uint j = tid; j < \{chunks}u; j += \{threads}u)
    $|        peak = max(peak, parts[j].x);
    $|    peak = block_max(peak, tid, lanes, partial);
    $|    float sum = 0;
    $|    if (peak > 0 && isfinite(peak)) {
    $|        for (uint j = tid; j < \{chunks}u; j += \{threads}u) {
    $|            float2 p = parts[j];
    $|            float ratio = p.x / peak;
    $|            sum += ratio * ratio * p.y;
    $|        }
    $|    }
    $|    float factor = precise::sqrt(block_sum(sum, tid, lanes, partial));
    $|    if (tid != 0) return;
    $|    bool finite = isfinite(peak);
    $|    uint errors = atomic_load_explicit(&prev.errors, memory_order_relaxed);
    $|    if (prev.step == \{@int.MAX_VALUE}u) errors |= \{TRAIN_OVERFLOW}u;
    $|    if (!finite && \{interval}u == 0u) errors |= \{TRAIN_BAD_GRAD}u;
    $|    if (finite && !isfinite(loss)) errors |= \{TRAIN_BAD_LOSS}u;
    $|    atomic_store_explicit(&out.errors, errors, memory_order_relaxed);
    $|    out.step = prev.step + uint(finite);
    $|    out.seed_lo = prev.seed_lo;
    $|    out.seed_hi = prev.seed_hi;
    $|    out.counter_lo = prev.counter_lo + \{advance}u;
    $|    out.counter_hi = prev.counter_hi + uint(out.counter_lo < prev.counter_lo);
    $|    out.scale = prev.scale;
    $|    out.good = 0;
    $|    if (\{interval}u != 0u) {
    $|        uint good = prev.good + 1u;
    $|        if (finite && good < \{interval}u) {
    $|            out.good = good;
    $|        } else {
    $|            float scale = prev.scale * (finite ? 2.0f : 0.5f);
    $|            if (isfinite(scale) && scale >= FLT_MIN) out.scale = scale;
    $|        }
    $|    }
    $|    out.loss = loss;
    $|    out.peak = peak;
    $|    out.factor = factor;
    $|    if (!finite) { out.clip = 0; return; }
    $|    \{clip}
    $|    \{rates}
    $|}
  { source, groups: 1, threads, }
}

///|
/// A single pass reads the old weight and moments, applies clipping before
/// regularization and writes a private candidate. On a scaled overflow copy
/// every slot unchanged so the next queued step sees the last valid state.
fn MetalRule::update_shader(
  self : MetalRule,
  sizes : Array[Int32],
  decay : Double,
) -> Shader {
  let pointers = [("weight", false), ("grad", false), ("result", true)]
  let mut skip = ""
  let mut check = "!isfinite(next)"
  for i in 0..<self.moments() {
    pointers.push(("m\{i}", false))
    pointers.push(("n\{i}", true))
    skip += "n\{i}[i] = m\{i}[i]; "
    check += " || !isfinite(n\{i}[i])"
  }
  let (args, select, groups) = parameter_grid(sizes, 256, 3, pointers)
  let d = metal_literal(decay)
  let update = match self {
    Momentum(momentum~, nesterov~) => {
      let m = metal_literal(momentum)
      let regularize = "g += w * \{d};"
      if momentum == 0 {
        "\{regularize} float next = w - c.rate * g;"
      } else {
        let direction = if nesterov { "g + v * \{m}" } else { "v" }
        (
          $|\{regularize}
          $|float v = m0[i] * \{m} + g;
          $|n0[i] = v;
          $|float next = w - c.rate * (\{direction});
        )
      }
    }
    Adaptive(beta1~, beta2~, eps~, decoupled~) => {
      let reg = if decoupled {
        "w *= 1.0f - lr * \{d};"
      } else {
        "g += w * \{d};"
      }
      (
        $|\{reg}
        $|float m = m0[i] * \{metal_literal(beta1)} + g * \{metal_literal(1 - beta1)};
        $|float v = m1[i] * \{metal_literal(beta2)} + g * \{metal_literal(1 - beta2)} * g;
        $|n0[i] = m;
        $|n1[i] = v;
        $|float next = w - (m / (precise::sqrt(v) * c.correction + \{metal_literal(eps)})) * c.rate;
      )
    }
  }
  let source =
    $|\{METAL_PRELUDE}
    $|\{TRAIN_CONTROL}
    $|kernel void tensail(device const float &scale [[buffer(0)]],
    $|    device Control &c [[buffer(1)]], device const float &lr [[buffer(2)]],
    $|    \{args}uint group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    $|    \{select}
    $|    uint i = local_group * 256u + tid;
    $|    if (i >= size) return;
    $|    float w = weight[i];
    $|    if (!isfinite(c.peak)) {
    $|        result[i] = w;
    $|        \{skip}
    $|        return;
    $|    }
    $|    float raw = grad[i] / scale;
    $|    float g = c.clip == 0 && c.peak > 0
    $|        ? (raw / c.peak) * c.clipped_peak : raw * c.clip;
    $|    \{update}
    $|    result[i] = next;
    $|    if (\{check}) atomic_fetch_or_explicit(&c.errors, \{TRAIN_BAD_UPDATE}u, memory_order_relaxed);
    $|}
  { source, groups, threads: 256, }
}
