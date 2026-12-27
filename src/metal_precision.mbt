///|
/// Round to nearest, ties to even. Do not round a NaN to infinity.
/// Use the same operation in standalone packing and fused attention.
const METAL_BFLOAT : String =
  #|inline ushort pack_bf(float x) {
  #|    uint bits = as_type<uint>(x);
  #|    uint upper = bits >> 16;
  #|    bool nan = (bits & 0x7fffffffu) > 0x7f800000u;
  #|    return nan ? ushort((upper & 0x8000u) | 0x7fc0u)
  #|               : ushort((bits + 0x7fffu + (upper & 1u)) >> 16);
  #|}
  #|inline float round_bf(float x) { return as_type<float>(uint(pack_bf(x)) << 16); }

///|
/// A private packed operand can be rounded in registers. Never move
/// this conversion across a scaling operation or a reduction.
fn DType::metal_rounded(self : DType, x : String) -> String {
  match self {
    BF16 => "round_bf(\{x})"
    F16 => "float(half(\{x}))"
    F32 => x
    F64 => abort("Metal does not support Float64")
  }
}

///|
/// Keep BF16 as raw words so the tiled kernel also works without native
/// bfloat support in the Metal shading language.
fn Half::pack_shader(self : Half, size : Int32) -> Shader {
  let (storage, convert) = match self {
    Binary16 => ("half", "half")
    BFloat16 => ("ushort", "pack_bf")
  }
  let source =
    $|\{METAL_PRELUDE}
    $|\{METAL_BFLOAT}
    $|kernel void tensail(device const float *x [[buffer(0)]],
    $|    device \{storage} *out [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    $|    if (i >= \{size}u) return;
    $|    out[i] = \{convert}(x[i]);
    $|}
  { source, groups: (size - 1) / 256 + 1, threads: 256, }
}

///|
/// Views created by matrix pullbacks retain their source's storage type.
fn Plan::operand_type(self : Plan, id : Int32) -> DType {
  let mut node = self.nodes[id]
  while node.op.device_alias() {
    node = self.nodes[node.args[0]]
  }
  match node.op {
    Pack(kind) => kind.dtype()
    _ => F32
  }
}

///|
fn DType::metal_operand(
  self : DType,
  i : Int32,
  index : String,
  width~ : Int32 = 1,
) -> (String, String) {
  let suffix = if width == 1 { "" } else { width.to_string() }
  let x = "a\{i}[\{index}]"
  let (storage, load) = match self {
    F16 => ("half", "float\{suffix}(\{x})")
    BF16 => ("ushort", "as_type<float\{suffix}>(uint\{suffix}(\{x}) << 16)")
    F32 => ("float", x)
    F64 => abort("Metal does not support Float64")
  }
  ("device const \{storage}\{suffix} *a\{i} [[buffer(\{i})]]", load)
}

///|
/// A compact input must be private to packing operations of exactly one
/// format, including uses through reshape/detach aliases. A returned alias
/// or a residual branch needs the original Float32 values.
fn Plan::input_formats(
  self : Plan,
  requested : ArrayView[Int32],
  available : Bool,
) -> Array[DType] raise TensorError {
  let formats = Array::make(self.input_count, F32)
  if requested.is_empty() {
    return formats
  }
  let eligible = Array::make(self.input_count, false)
  for i in requested {
    guard i >= 0 && i < self.input_count else {
      raise IndexError("invalid compact input \{i}")
    }
    eligible[i] = true
  }
  if !available || !self.mixed {
    return formats
  }
  let owners = self.owners()
  for output in self.outputs {
    let id = owners[output]
    if id < self.input_count {
      eligible[id] = false
    }
  }
  for i, node in self.nodes {
    if owners[i] != i {
      continue
    }
    for arg in node.args {
      let id = owners[arg]
      if id >= self.input_count || !eligible[id] {
        continue
      }
      if node.op is Pack(kind) &&
        (formats[id] == F32 || formats[id] == kind.dtype()) {
        formats[id] = kind.dtype()
      } else {
        formats[id] = F32
        eligible[id] = false
      }
    }
  }
  formats
}
