///|
/// Keep BF16 as raw words so the tiled kernel also works without native
/// bfloat support in the Metal shading language.
fn Half::pack_shader(self : Half, size : Int32) -> Shader {
  let (storage, convert) = match self {
    Binary16 => ("half", "out[i] = half(x[i]);")
    BFloat16 => {
      // Round to nearest, ties to even. Do not round a NaN to infinity.
      let body =
        #|uint bits = as_type<uint>(x[i]);
        #|    uint upper = bits >> 16;
        #|    bool nan = (bits & 0x7fffffffu) > 0x7f800000u;
        #|    out[i] = nan ? ushort((upper & 0x8000u) | 0x7fc0u)
        #|                 : ushort((bits + 0x7fffu + (upper & 1u)) >> 16);
      ("ushort", body)
    }
  }
  let source =
    $|\{METAL_PRELUDE}
    $|kernel void tensail(device const float *x [[buffer(0)]],
    $|    device \{storage} *out [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    $|    if (i >= \{size}u) return;
    $|    \{convert}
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
) -> (String, String) {
  let x = "a\{i}[\{index}]"
  let (storage, load) = match self {
    F16 => ("half", "float(\{x})")
    BF16 => ("ushort", "as_type<float>(uint(\{x}) << 16)")
    F32 => ("float", x)
    F64 => abort("Metal does not support Float64")
  }
  ("device const \{storage} *a\{i} [[buffer(\{i})]]", load)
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
