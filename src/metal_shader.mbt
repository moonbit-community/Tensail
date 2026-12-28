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
fn metal_arguments(
  n : Int32,
  overwrite? : Int32,
  storage~ : String = "float",
  indexed~ : Bool = false,
) -> String {
  let args = Array::makei(n, i => "device const float *a\{i} [[buffer(\{i})]]")
  if indexed {
    args.push("device const uint *ids [[buffer(\{n})]]")
  }
  match overwrite {
    Some(i) => args[i] = "device float *out [[buffer(\{i})]]"
    None => args.push("device \{storage} *out [[buffer(\{args.length()})]]")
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
  storage~ : String = "float",
) -> (String, String, String) {
  let arity = self.args.length()
  let params = Array::makei(arity, i => "device const float *a\{i}")
  let stochastic = self.stochastic(plan)
  let arguments = Array::makei(arity, i => {
    if Some(i) == overwrite {
      ", out"
    } else {
      ", a\{i}"
    }
  })
  let domain = plan.nodes[target].shape
  let names : Map[Int32, String] = Map([])
  let lines = [map_prelude()]
  let loads = []
  let first = self.body[0]
  let node = plan.nodes[first]
  let indexed = match node.op {
    Gather(spec) => {
      let (address, pos) = spec.gather_load(plan.nodes[self.args[0]].shape)
      lines.push(address)
      loads.push("float v0 = a0[\{pos}];")
      true
    }
    Scatter(spec) => {
      // Only single-target scatters can join a consumer. Each lane
      // reconstructs its contribution, without a dense target buffer.
      let width = node.shape[spec.axis]
      lines.push(spec.ids.address_function())
      loads.push("uint row = i / \{width}u;")
      loads.push(
        "float v0 = ids[index_at(row)] == i % \{width}u ? a0[row] : 0.0f;",
      )
      true
    }
    _ => false
  }
  if indexed {
    names[first] = "v0"
    params.push("device const uint *ids")
    arguments.push(", ids")
  }
  let mut bindings = metal_arguments(arity, overwrite?, storage~, indexed~)
  if stochastic {
    let buffers = params.length()
    params.push("device const uint *stream")
    arguments.push(", stream")
    let slot = if overwrite is None { buffers + 1 } else { buffers }
    bindings += ", device const uint *stream [[buffer(\{slot})]]"
  }
  let formal = if params.is_empty() { "" } else { ", " + params.join(", ") }
  let start = if indexed { 1 } else { 0 }
  for j in start..<arity {
    let arg = self.args[j]
    let pos = metal_index(plan.nodes[arg].shape, domain, "i")
    names[arg] = "v\{j}"
    loads.push("float v\{j} = a\{j}[\{pos}];")
  }
  lines.push("inline float load_at(uint i\{formal}) {")
  lines.append(loads)
  for j, id in self.body {
    let node = plan.nodes[id]
    if node.op is (Normalize(_) | NormGrad(_) | Softmax(_)) {
      lines.push("return \{names[target]};\n}")
      lines.push("inline float finish_at(float value, uint i\{formal}) {")
      lines.append(loads)
      names[id] = "value"
      continue
    }
    guard node.map_expression(names) is Some(expr) else { continue }
    let name = "v\{arity + j}"
    lines.push("float \{name} = \{expr};")
    names[id] = name
  }
  let last = if plan.nodes[self.result].op is (Sum(_) | Pack(_)) {
    target
  } else {
    self.result
  }
  lines.push("return \{names[last]};\n}\n")
  (lines.join("\n"), arguments.join(""), bindings)
}

///|
/// Convert after the entire expression, exactly where a standalone pack
/// would round. Packing is always terminal and cannot overwrite its input.
fn Step::destination(
  self : Step,
  plan : Plan,
) -> (Int32, String, String, String) {
  let node = plan.nodes[self.result]
  match node.op {
    Pack(Binary16) => (node.args[0], "half", "half", "")
    Pack(BFloat16) => (node.args[0], "ushort", "pack_bf", METAL_BFLOAT)
    _ => (self.result, "float", "", "")
  }
}

///|
fn Step::map_shader(
  self : Step,
  plan : Plan,
  size : Int32,
  overwrite? : Int32,
) -> Shader {
  let (target, storage, convert, helpers) = self.destination(plan)
  let (head, params, args) = self.load_function(
    plan,
    target,
    overwrite?,
    storage~,
  )
  let value = "\{convert}(load_at(i\{params}))"
  if self.stochastic(plan) {
    // One Philox block supplies four adjacent values. Unrolling exposes
    // the common counter to the compiler, including a short final block.
    let source =
      $|\{head}
      $|\{helpers}
      $|kernel void tensail(\{args}, uint block [[thread_position_in_grid]]) {
      $|    #pragma unroll
      $|    for (uint lane = 0; lane < 4u; ++lane) {
      $|        uint i = block * 4u + lane;
      $|        if (i < \{size}u) out[i] = \{value};
      $|    }
      $|}
    return { source, groups: (size - 1) / 1024 + 1, threads: 256, }
  }
  let source =
    $|\{head}
    $|\{helpers}
    $|kernel void tensail(\{args}, uint i [[thread_position_in_grid]]) {
    $|    if (i < \{size}u) out[i] = \{value};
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

///|
fn map_prelude() -> String {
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
  prelude
}

///|
fn Instruction::map_expression(
  self : Instruction,
  names : Map[Int32, String],
) -> String? {
  let value = match self.op {
    Fill(v) => metal_literal(v)
    Random(site, draw) =>
      draw.metal_expr(
        site,
        if self.args.is_empty() {
          ""
        } else {
          names[self.args[0]]
        },
      )
    Expand | Detach => names[self.args[0]]
    Map(op) => op.metal_expr(names[self.args[0]])
    Zip(op) => {
      let sign = match op {
        Plus => "+"
        Minus => "-"
        Times => "*"
        Divide => "/"
      }
      "\{names[self.args[0]]} \{sign} \{names[self.args[1]]}"
    }
    _ => return None
  }
  Some(value)
}

///|
/// Specialized kernels provide the root's scalar 'total' and its logical
/// output index 'i'. Only pointwise operands after the root are loaded at
/// that index. The root's own inputs may have unrelated shapes and types.
priv struct Epilogue {
  header : String
  bindings : String
  transform : String?
}

///|
fn Epilogue::store(self : Epilogue) -> String {
  self.transform.unwrap_or("out[i] = total;")
}

///|
fn Step::epilogue(self : Step, plan : Plan) -> Epilogue {
  let root = plan.nodes[self.root]
  let (target, storage, convert, helpers) = self.destination(plan)
  let names : Map[Int32, String] = Map([])
  let args = []
  let lines = []
  for j in root.args.length()..<self.args.length() {
    let arg = self.args[j]
    args.push("device const float *a\{j} [[buffer(\{j})]]")
    let pos = metal_index(plan.nodes[arg].shape, root.shape, "i")
    lines.push("float v\{j} = a\{j}[\{pos}];")
    names[arg] = "v\{j}"
  }
  let slot = self.args.length()
  args.push("device \{storage} *out [[buffer(\{slot})]]")
  if self.stochastic(plan) {
    args.push("device const uint *stream [[buffer(\{slot + 1})]]")
  }
  if self.root == self.result {
    return {
      header: METAL_PRELUDE,
      bindings: args.join(", "),
      transform: None,
    }
  }
  names[self.root] = "total"
  for j, id in self.body {
    if id == self.root || plan.nodes[id].op is Pack(_) {
      continue
    }
    let expr = plan.nodes[id].map_expression(names).unwrap()
    let name = "v\{self.args.length() + j}"
    lines.push("float \{name} = \{expr};")
    names[id] = name
  }
  lines.push("out[i] = \{convert}(\{names[target]});")
  {
    header: map_prelude() + "\n" + helpers,
    bindings: args.join(", "),
    transform: Some(lines.join("\n")),
  }
}

///|
/// Both matrix and convolution tiles compute up to 32 x 32 values per
/// SIMD group. Only full, unmodified tiles can go straight to the output.
/// Otherwise stage once, then write each owned coordinate exactly once.
/// A matrix load may have shifted its origin inward to cover a short tile.
fn Epilogue::store_tile(
  self : Epilogue,
  m : Int32,
  n : Int32,
  height : Int32,
) -> String {
  if self.transform is None && m % height == 0 && n % 32 == 0 {
    return (
      $|for (uint r = 0; r < \{height/8}u; ++r)
      $|    for (uint c = 0; c < 4; ++c) {
      $|        uint i = (batch * \{m}u + row + 8u * r) * \{n}u + col + 8u * c;
      $|        simdgroup_store(sum[r][c], out + i, \{n});
      $|    }
    )
  }
  (
    $|threadgroup float scratch[\{height*32}];
    $|for (uint r = 0; r < \{height/8}u; ++r)
    $|    for (uint c = 0; c < 4; ++c)
    $|        simdgroup_store(sum[r][c], scratch + 256u * r + 8u * c, 32);
    $|simdgroup_barrier(mem_flags::mem_threadgroup);
    $|if (col + lane >= firstCol && col + lane < \{n}u)
    $|    for (uint r = firstRow - row; r < \{height}u && row + r < \{m}u; ++r) {
    $|        uint i = (batch * \{m}u + row + r) * \{n}u + col + lane;
    $|        float total = scratch[r * 32u + lane];
    $|        \{self.store()}
    $|    }
  )
}
