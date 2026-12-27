///|
/// MPS consumes IEEE half inputs. Bfloat16 uses raw words so the fallback
/// kernels also work without a native bfloat shader type.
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
fn Operation::operand_type(self : Operation) -> DType {
  match self {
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
