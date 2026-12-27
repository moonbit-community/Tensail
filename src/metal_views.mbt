///|
/// Fold singleton axes out of a logical-to-physical offset expression.
fn Layout::metal_position(layout : Layout, index : String) -> String {
  let mut stride = 1
  let terms = ["\{layout.offset}u"]
  for i = layout.shape.length() - 1; i >= 0; i = i - 1 {
    let n = layout.shape[i]
    if n > 1 {
      terms.push("((\{index} / \{stride}u) % \{n}u) * \{layout.strides[i]}u")
      stride *= n
    }
  }
  terms.join(" + ")
}

///|
/// A device view changing linear order requires a separate destination.
fn view_shader(size : Int32, layout : Layout) -> Shader {
  let index = layout.metal_position("i")
  let source =
    $|\{METAL_PRELUDE}
    $|kernel void tensail(\{metal_arguments(1)}, uint i [[thread_position_in_grid]]) {
    $|    if (i < \{size}u) out[i] = a0[\{index}];
    $|}
  { source, groups: (size - 1) / 256 + 1, threads: 256, }
}

///|
/// One thread per element of the original input. A positive-step slice is
/// injective so the reverse map needs neither atomics nor a prior clear.
fn Step::scatter_shader(
  self : Step,
  shape : Array[Int32],
  slice : AxisSlice,
) -> Shader {
  let size = product(shape)
  if slice.count == 0 {
    return self.fill_shader(size, "0.0f")
  }
  let stride = product(shape[slice.axis + 1:])
  let width = shape[slice.axis]
  let source =
    $|\{METAL_PRELUDE}
    $|kernel void tensail(\{metal_arguments(1)}, uint i [[thread_position_in_grid]]) {
    $|    if (i >= \{size}u) return;
    $|    uint row = i / \{stride}u;
    $|    uint col = row % \{width}u;
    $|    uint delta = col - \{slice.start}u;
    $|    uint j = delta / \{slice.step}u;
    $|    bool keep = col >= \{slice.start}u && delta % \{slice.step}u == 0u && j < \{slice.count}u;
    $|    uint offset = ((row / \{width}u) * \{slice.count}u + j) * \{stride}u + i % \{stride}u;
    $|    out[i] = keep ? a0[offset] : 0.0f;
    $|}
  { source, groups: (size - 1) / 256 + 1, threads: 256, }
}
