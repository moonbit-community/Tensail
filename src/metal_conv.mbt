///|
/// Coordinates below zero wrap as uint. Window validation bounds the
/// positive span to signed Int32, so a single upper bound rejects them.
fn Window::sample_position(self : Window, pos : String, tap : String) -> String {
  "(\{pos}) * \{self.step}u + (\{tap}) * \{self.dilation}u - \{self.pad}u"
}

///|
/// Solve the same window equation for the output coordinate. A strided
/// convolution contributes only on the original sampling lattice.
fn Window::reverse_position(
  self : Window,
  pos : String,
  tap : String,
  name : String,
) -> String {
  let delta = "(\{pos}) + \{self.pad}u - (\{tap}) * \{self.dilation}u"
  if self.step == 1 {
    return "uint \{name} = \{delta}; if (\{name} >= \{self.count}u) continue;"
  }
  (
    $|uint d\{name} = \{delta};
    $|uint \{name} = d\{name} / \{self.step}u;
    $|if (\{name} >= \{self.count}u || d\{name} % \{self.step}u) continue;
  )
}

///|
/// One owner per output pixel for small channel counts, depthwise and
/// strided transpose. Only valid taps are loaded, with FP32 accumulation.
fn Conv2d::pixel_shader(
  self : Conv2d,
  result : ConvResult,
  a : DType,
  b : DType,
  tail : Epilogue,
) -> Shader {
  let { h, w, groups, .. } = self
  let ci = self.filters[1]
  let co = self.filters[0] / groups
  let area = h.kernel * w.kernel
  let shape = self.shape(result)
  let count = product(shape)
  let plane = shape[2] * shape[3]
  let (channels, outputs, span, coords, weight) = match result {
    Features => {
      let lines =
        $|uint sy = \{h.sample_position("y", "ky")};
        $|uint sx = \{w.sample_position("x", "kx")};
        $|if (sy >= \{h.size}u || sx >= \{w.size}u) continue;
      (ci, co, w.size, lines, "oc * \{ci}u + c")
    }
    Image => {
      let lines =
        $|\{h.reverse_position("y","ky","sy")}
        $|\{w.reverse_position("x","kx","sx")}
      (co, ci, w.count, lines, "(group * \{co}u + c) * \{ci}u + oc % \{ci}u")
    }
    Filters => abort("filter gradients reduce over batches and pixels")
  }
  let input_plane = if result is Features {
    h.size * w.size
  } else {
    h.count * w.count
  }
  let (ah, left) = a.metal_operand(0, "src")
  let (bh, right) = b.metal_operand(1, "kernel_offset")
  let source =
    $|\{tail.header}
    $|kernel void tensail(\{ah}, \{bh}, \{tail.bindings},
    $|    uint i [[thread_position_in_grid]]) {
    $|    if (i >= \{count}u) return;
    $|    uint p = i % \{plane}u, oc = (i / \{plane}u) % \{shape[1]}u;
    $|    uint batch = i / \{plane * shape[1]}u, group = oc / \{outputs}u;
    $|    uint y = p / \{shape[3]}u, x = p % \{shape[3]}u;
    $|    float total = 0;
    $|    for (uint c = 0; c < \{channels}u; ++c) {
    $|        uint base = ((batch * \{groups}u + group) * \{channels}u + c) * \{input_plane}u;
    $|        uint filter = (\{weight}) * \{area}u;
    $|        for (uint ky = 0; ky < \{h.kernel}u; ++ky)
    $|            for (uint kx = 0; kx < \{w.kernel}u; ++kx) {
    $|                \{coords}
    $|                uint src = base + sy * \{span}u + sx;
    $|                uint kernel_offset = filter + ky * \{w.kernel}u + kx;
    $|                total = fma(\{left}, \{right}, total);
    $|            }
    $|    }
    $|    \{tail.store()}
    $|}
  { source, groups: (count - 1) / 256 + 1, threads: 256, }
}

///|
/// Filter gradients often have very few output tiles but a long reduction
/// over batches and spatial positions. Keep partials below 4 MiB and use
/// only the schedule's shared reduction scratch slot.
fn Conv2d::filter_partitions(self : Conv2d) -> Int32 {
  let depth = self.image[0] * self.h.count * self.w.count
  let size = product(self.filters)
  // Very small filters use a full workgroup for each coefficient, so
  // another dispatch only pays off for much longer reductions.
  let chunk = if size < 256 { 8192 } else { 128 }
  (depth / chunk).min(16).min(1048576 / size).max(1)
}

///|
/// Reduce all batches directly into each weight. No per-example matrix of
/// weight gradients and no nondeterministic atomic floating-point updates.
fn Conv2d::filter_shader(
  self : Conv2d,
  a : DType,
  b : DType,
  parts : Int32,
) -> Shader {
  let { h, w, .. } = self
  let ci = self.filters[1]
  let co = self.filters[0] / self.groups
  let area = h.kernel * w.kernel
  let pixels = h.count * w.count
  let length = self.image[0] * pixels
  let threads = row_threads(length / parts)
  let size = product(self.filters)
  let (ah, left) = a.metal_operand(0, "src")
  let (bh, right) = b.metal_operand(1, "grad")
  let source =
    $|\{METAL_PRELUDE}
    $|\{metal_collective(threads, false)}
    $|kernel void tensail(\{ah}, \{bh}, device float *out [[buffer(2)]],
    $|    uint group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    $|    uint lanes [[threads_per_simdgroup]]) {
    $|    threadgroup float partial[\{threads}];
    $|    uint part = group / \{size}u, i = group % \{size}u;
    $|    uint oc = i / \{ci * area}u, ic = oc / \{co}u * \{ci}u + (i / \{area}u) % \{ci}u;
    $|    uint ky = i / \{w.kernel}u % \{h.kernel}u, kx = i % \{w.kernel}u;
    $|    float sum = 0;
    $|    for (uint j = part * \{threads}u + tid; j < \{length}u; j += \{threads * parts}u) {
    $|        uint batch = j / \{pixels}u, p = j % \{pixels}u;
    $|        uint y = \{h.sample_position("p / \{w.count}u","ky")};
    $|        uint x = \{w.sample_position("p % \{w.count}u","kx")};
    $|        if (y >= \{h.size}u || x >= \{w.size}u) continue;
    $|        uint src = ((batch * \{self.image[1]}u + ic) * \{h.size}u + y) * \{w.size}u + x;
    $|        uint grad = (batch * \{self.filters[0]}u + oc) * \{pixels}u + p;
    $|        sum = fma(\{left}, \{right}, sum);
    $|    }
    $|    float total = block_sum(sum, tid, lanes, partial);
    $|    if (tid == 0) out[group] = total;
    $|}
  { source, groups: size * parts, threads, }
}

///|
/// Partial tiles are contiguous in kernel order. Adjacent threads read
/// adjacent coefficients, with one deterministic sum per coefficient.
fn merge_filters(size : Int32, parts : Int32) -> Shader {
  let source =
    $|\{METAL_PRELUDE}
    $|kernel void tensail(\{metal_arguments(1)}, uint i [[thread_position_in_grid]]) {
    $|    if (i >= \{size}u) return;
    $|    float total = 0;
    $|    for (uint p = 0; p < \{parts}u; ++p) total += a0[p * \{size}u + i];
    $|    out[i] = total;
    $|}
  { source, groups: (size - 1) / 256 + 1, threads: 256, }
}
