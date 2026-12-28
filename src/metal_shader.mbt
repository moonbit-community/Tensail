///|
/// Source is generated from the closed set of graph operations. No user
/// strings enter a shader. Names are local to a step so equivalent steps
/// can share a pipeline even if they have different graph and storage IDs.
priv struct Shader {
  source : String
  groups : Int32
  threads : Int32
}

///|
const METAL_PRELUDE : String = "#include <metal_stdlib>\nusing namespace metal;\n"

///|
/// Preserve signed zero, infinities and NaNs without relying on a textual
/// representation of a floating-point literal.
fn metal_literal(value : Double) -> String {
  let bits = Float::from_double(value).reinterpret_as_uint()
  "as_type<float>(\{bits}u)"
}

///|
fn Pointwise::metal_expr(self : Pointwise, x : String) -> String {
  match self {
    Scalar(Scale(v)) => "\{x} * \{metal_literal(v)}"
    Scalar(Shift(v)) => "\{x} + \{metal_literal(v)}"
    Scalar(Squared) => "\{x} * \{x}"
    Scalar(Rectify) => "\{x} < 0.0f ? 0.0f : \{x}"
    Positive => "\{x} > 0.0f ? 1.0f : 0.0f"
    Tanh => "tanh(\{x})"
    Sigmoid => "logistic(\{x})"
    Softplus => "softplus(\{x})"
    Absolute => "abs(\{x})"
    AbsSlope =>
      "isnan(\{x}) ? \{x} : (\{x} == 0.0f ? 0.0f : copysign(1.0f, \{x}))"
    Clamp(low, high) => {
      let lo = metal_literal(low)
      let hi = metal_literal(high)
      "\{x} < \{lo} ? \{lo} : (\{x} > \{hi} ? \{hi} : \{x})"
    }
    ClampSlope(low, high) => {
      // Compare Float32 inputs to the original Double endpoints even
      // when rounding the bound moves it outside the interval.
      let lower = if Float::from_double(low).to_double() < low {
        ">"
      } else {
        ">="
      }
      let upper = if Float::from_double(high).to_double() > high {
        "<"
      } else {
        "<="
      }
      "float(\{x} \{lower} \{metal_literal(low)} && \{x} \{upper} \{metal_literal(high)})"
    }
    Silu => "\{x} * logistic(\{x})"
    Gelu => "0.5f * \{x} * (1.0f + gelu_tanh(\{x}))"
    GeluSlope => "gelu_slope(\{x})"
    Exp => "exp(\{x})"
    Log => "log(\{x})"
    Scalar(Root) => "sqrt(\{x})"
  }
}

///|
/// Map a linear index into a dense input, skipping broadcast axes. Products
/// fit signed Int32 by construction. Metal uses uint for the final partial
/// threadgroup, which may extend beyond the signed element limit.
fn metal_index(
  input : ArrayView[Int32],
  domain : ArrayView[Int32],
  index : String,
) -> String {
  let size = product(input)
  if size <= 1 {
    return "0u"
  }
  if size == product(domain) {
    return index
  }
  let mut stride = 1
  let mut step = 1
  let terms = []
  for i = input.length() - 1; i >= 0; i = i - 1 {
    if input[i] > 1 {
      terms.push("((\{index} / \{stride}u) % \{input[i]}u) * \{step}u")
      step *= input[i]
    }
    stride *= domain[i + domain.length() - input.length()]
  }
  terms.join(" + ")
}

///|
/// When a step takes over its last input, bind that buffer once as read/write.
/// Never pass aliased device pointers to separate kernel arguments.
fn metal_arguments(n : Int32, overwrite? : Int32) -> String {
  let args = Array::makei(n, i => "device const float *a\{i} [[buffer(\{i})]]")
  match overwrite {
    Some(i) => args[i] = "device float *out [[buffer(\{i})]]"
    None => args.push("device float *out [[buffer(\{n})]]")
  }
  args.join(", ")
}

///|
/// Generate the load and finish functions and their bindings. Reductions call
/// this function at their load index, keeping intermediate values in registers.
fn Step::load_function(
  self : Step,
  plan : Plan,
  target : Int32,
  overwrite? : Int32,
) -> (String, String, String) {
  let ndim = self.args.length()
  let params = Array::makei(ndim, i => "device const float *a\{i}")
  let formal = if params.is_empty() { "" } else { ", " + params.join(", ") }
  let actuals = Array::makei(ndim, i => {
    if Some(i) == overwrite {
      ", out"
    } else {
      ", a\{i}"
    }
  }).join("")
  let domain = plan.nodes[target].shape
  let names : Map[Int32, String] = Map([])
  let prelude =
    $|\{METAL_PRELUDE}
    $|constant float gelu_scale = \{metal_literal(GELU_SCALE)};
    $|constant float gelu_cubic = \{metal_literal(GELU_CUBIC)};
    $|inline float gelu_tanh(float x) {
    $|    return tanh(gelu_scale * x * (1.0f + gelu_cubic * x * x));
    $|}
    $|inline float gelu_slope(float x) {
    $|    float t = gelu_tanh(x);
    $|    if (abs(t) == 1.0f) return t > 0.0f ? 1.0f : 0.0f;
    $|    return 0.5f * (1.0f + t + x * (1.0f - t * t) * gelu_scale
    $|                        * (1.0f + 3.0f * gelu_cubic * x * x));
    $|}
    $|inline float logistic(float x) {
    $|    float z = exp(-abs(x));
    $|    return (x >= 0.0f ? 1.0f : z) / (1.0f + z);
    $|}
    $|inline float softplus(float x) {
    $|    float z = exp(-abs(x));
    $|    float u = 1.0f + z;
    $|    // Recover the part lost to rounding in (1 + z), including u == 1.
    $|    return max(x, 0.0f) + (precise::log(u) + (z - (u - 1.0f)) / u);
    $|}
  let lines = [prelude]
  let loads = []
  for j, arg in self.args {
    let pos = metal_index(plan.nodes[arg].shape, domain, "i")
    names[arg] = "v\{j}"
    loads.push("float v\{j} = a\{j}[\{pos}];")
  }
  lines.push("inline float load_at(uint i\{formal}) {")
  lines.append(loads)
  for j, id in self.body {
    let node = plan.nodes[id]
    let expr = match node.op {
      Fill(v) => metal_literal(v)
      Expand | Detach => names[node.args[0]]
      Map(op) => op.metal_expr(names[node.args[0]])
      Zip(op) => {
        let sign = match op {
          Plus => "+"
          Minus => "-"
          Times => "*"
          Divide => "/"
        }
        "\{names[node.args[0]]} \{sign} \{names[node.args[1]]}"
      }
      Normalize(_) | NormGrad(_) | Softmax(_) => {
        lines.push("return \{names[target]};\n}")
        lines.push("inline float finish_at(float value, uint i\{formal}) {")
        lines.append(loads)
        names[id] = "value"
        continue
      }
      _ => continue
    }
    let name = "v\{ndim + j}"
    lines.push("float \{name} = \{expr};")
    names[id] = name
  }
  let last = if plan.nodes[self.root].op is Sum(_) {
    target
  } else {
    self.result
  }
  lines.push("return \{names[last]};\n}\n")
  (lines.join("\n"), actuals, metal_arguments(ndim, overwrite?))
}

///|
fn Step::map_shader(
  self : Step,
  plan : Plan,
  size : Int32,
  overwrite? : Int32,
) -> Shader {
  let (head, params, args) = self.load_function(plan, self.result, overwrite?)
  let source =
    $|\{head}
    $|kernel void tensail(\{args}, uint i [[thread_position_in_grid]]) {
    $|    if (i < \{size}u) out[i] = load_at(i\{params});
    $|}
  { source, groups: (size - 1) / 256 + 1, threads: 256, }
}

///|
/// A sum with zero width or a GEMM with zero inner dimension still has a
/// nonempty destination. Never read uninitialized scratch in these cases.
fn Step::fill_shader(self : Step, n : Int32, value : String) -> Shader {
  let args = metal_arguments(self.args.length())
  let source =
    $|\{METAL_PRELUDE}
    $|kernel void tensail(\{args}, uint i [[thread_position_in_grid]]) {
    $|    if (i < \{n}u) out[i] = \{value};
    $|}
  { source, groups: (n - 1) / 256 + 1, threads: 256, }
}
