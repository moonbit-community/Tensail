///|
/// Immutable dense Int32 storage. Bounds travel with the buffer, so replay
/// can validate each binding without reading indices back from the GPU.
struct MetalIndices {
  data : MetalHandle
  shape : Array[Int32]
  low : Int32
  high : Int32
}

///|
/// Device-generated grids carry a proven range, without a min/max readback.
fn MetalDriver::index_buffer(
  self : MetalDriver,
  shape : Array[Int32],
  low : Int32,
  high : Int32,
) -> MetalIndices raise TensorError {
  let n = product(shape)
  {
    data: self.buffer(n),
    shape,
    low: if n == 0 {
      0
    } else {
      low
    },
    high: if n == 0 {
      -1
    } else {
      high
    },
  }
}

///|
/// Upload an integer grid in logical order. Bounds depend on its consumer,
/// so even negative values can be round-tripped.
pub fn Indices::to_metal(self : Indices) -> MetalIndices raise TensorError {
  capture_forbidden("device transfer during capture")
  let driver = require_metal()
  let n = self.numel()
  let values = if self.layout.contiguous && self.layout.offset == 0 {
    self.data
  } else {
    FixedArray::makei(n, i => self.data[self.layout.position(i)])
  }
  let mut low = @int.MAX_VALUE
  let mut high = @int.MIN_VALUE
  for i in 0..<n {
    low = low.min(values[i])
    high = high.max(values[i])
  }
  let data = (driver.upload_indices)(values, n)
  guard (driver.valid)(data) else {
    raise DeviceError("Metal index upload failed")
  }
  { data, shape: self.layout.shape, low, high, }
}

///|
/// Dimensions without a device transfer.
pub fn MetalIndices::shape(self : MetalIndices) -> Array[Int32] {
  self.shape.copy()
}

///|
/// Copy the exact 32-bit values back to the host.
pub fn MetalIndices::download(self : MetalIndices) -> Indices raise TensorError {
  capture_forbidden("device transfer during capture")
  let driver = require_metal()
  let data = FixedArray::make(product(self.shape), 0)
  guard (driver.download_indices)(self.data, data) else {
    raise DeviceError("Metal index download failed")
  }
  { data, layout: Layout::dense(self.shape), }
}

///|
/// Intersect bounds of all live uses, including those introduced by VJPs.
/// Unused positional inputs still retain their shape contract.
fn Plan::index_limits(self : Plan) -> Array[Int32?] {
  let limits : Array[Int32?] = Array::make(self.index_shapes.length(), None)
  for node in self.nodes {
    let (spec, source) = match node.op {
      Gather(s) => (s, self.nodes[node.args[0]].shape)
      Scatter(s) => (s, node.shape)
      _ => continue
    }
    if product(spec.ids.shape) == 0 {
      continue
    }
    let i = spec.ids.slot
    let size = source[spec.axis]
    limits[i] = Some(size.min(limits[i].unwrap_or(size)))
  }
  limits
}

///|
fn Plan::check_indices(
  self : Plan,
  indices : ArrayView[MetalIndices],
  limits : Array[Int32?],
) -> Unit raise TensorError {
  self.check_index_count(indices.length())
  for i, ids in indices {
    self.check_index_shape(i, ids.shape)
    if limits[i] is Some(n) && (ids.low < 0 || ids.high >= n) {
      raise IndexError("index input \{i} out of bounds for size \{n}")
    }
  }
}

///|
/// Each layout may refer to its input position multiple times. Emit one
/// assignment per expansion to keep shader size linear through reshapes.
fn IndexView::address_function(self : IndexView) -> String {
  let lines = ["inline uint index_at(uint i) {"]
  for i = self.broadcasts.length() - 1; i >= 0; i = i - 1 {
    lines.push("    i = \{self.broadcasts[i].metal_position("i")};")
  }
  lines.push("    return i;\n}")
  lines.join("\n")
}

///|
fn Indexing::gather_load(
  self : Indexing,
  source : Array[Int32],
) -> (String, String) {
  let grid = self.grid(source)
  let strides = Layout::dense(source).strides
  let pitch = strides[self.axis]
  strides[self.axis] = 0
  let base = Layout::view(grid.shape, strides, 0).metal_position("i")
  (grid.address_function(), "\{base} + ids[index_at(i)] * \{pitch}u")
}

///|
/// Each destination owns its sum. Traverse only the selected axis, in the
/// same order as eager scatter_add. This also handles partial grids, e.g.
/// one target per logit row, without atomics or a separate clearing kernel.
fn Indexing::scatter_add_shader(
  self : Indexing,
  shape : Array[Int32],
  base : Bool,
) -> Shader {
  let size = product(shape)
  let grid = self.grid(shape)
  let axis = self.axis
  let m = grid.shape[axis]
  let stride = product(grid.shape[axis + 1:])
  let pitch = product(shape[axis + 1:])
  let steps = Layout::dense(grid.shape).strides
  steps[axis] = 0
  let start = Layout::view(shape, steps, 0).metal_position("i")
  let conditions = []
  let mut span = 1
  for j = shape.length() - 1; j >= 0; j = j - 1 {
    if j != axis && shape[j] != grid.shape[j] {
      conditions.push("i / \{span}u % \{shape[j]}u < \{grid.shape[j]}u")
    }
    span *= shape[j]
  }
  let inside = if conditions.is_empty() {
    "true"
  } else {
    conditions.join(" && ")
  }
  let init = if base { "base[i]" } else { "0.0f" }
  let extra = if base { "device const float *base [[buffer(1)]]," } else { "" }
  let slot = if base { 2 } else { 1 }
  let source =
    $|\{METAL_PRELUDE}
    $|\{grid.address_function()}
    $|kernel void tensail(device const float *v [[buffer(0)]], \{extra}
    $|    device const uint *ids [[buffer(\{slot})]], device float *out [[buffer(\{slot + 1})]],
    $|    uint i [[thread_position_in_grid]]) {
    $|    if (i >= \{size}u) return;
    $|    float s = \{init};
    $|    if (\{inside}) {
    $|        uint row = i / \{pitch}u % \{shape[axis]}u;
    $|        uint j = \{start};
    $|        for (uint k = 0; k < \{m}u; ++k, j += \{stride}u) {
    $|            if (\{self.used_row()} && ids[index_at(j)] == row) s += v[j];
    $|        }
    $|    }
    $|    out[i] = s;
    $|}
  { source, groups: (size - 1) / 256 + 1, threads: 256, }
}

///|
/// Scanning a long index list once per vocabulary row scales poorly.
/// Amortize a separate initialization pass over enough indexed work.
fn Indexing::split_scatter(self : Indexing, shape : Array[Int32]) -> Bool {
  let count = if self.mode is Grid {
    self.ids.shape[self.axis]
  } else {
    product(self.ids.shape)
  }
  shape[self.axis] >= 32 && count >= 16 && product(self.ids.shape) > 0
}

///|
fn Indexing::used_row(self : Indexing) -> String {
  match self.mode {
    Lookup(Some(pad), _) => "row != \{pad}u"
    _ => "true"
  }
}

///|
fn initialize_scatter(size : Int32, base : Bool) -> Shader {
  let args = if base { metal_arguments(1) } else { metal_arguments(0) }
  let value = if base { "a0[i]" } else { "0.0f" }
  let source =
    $|\{METAL_PRELUDE}
    $|kernel void tensail(\{args}, uint i [[thread_position_in_grid]]) {
    $|    if (i < \{size}u) out[i] = \{value};
    $|}
  { source, groups: (size - 1) / 256 + 1, threads: 256, }
}

///|
/// Each (slice, stripe) owns a disjoint set of destinations. Every writer
/// visits its indices in increasing order, including duplicate runs. The
/// number of stripes is bounded independently of vocabulary size.
fn Indexing::striped_scatter(self : Indexing, shape : Array[Int32]) -> Shader {
  let grid = self.grid(shape)
  let outer = grid.shape.copy()
  let axis = self.axis
  outer[axis] = 1
  let lanes = product(outer)
  let stripes = ((1024 - 1) / lanes + 1).min(32)
  let workers = lanes * stripes
  let src = Layout::view(outer, Layout::dense(grid.shape).strides, 0)
  let dst = Layout::view(outer, Layout::dense(shape).strides, 0)
  let source =
    $|\{METAL_PRELUDE}
    $|\{grid.address_function()}
    $|kernel void tensail(device const float *v [[buffer(0)]],
    $|    device const uint *ids [[buffer(1)]], device float *out [[buffer(2)]],
    $|    uint i [[thread_position_in_grid]]) {
    $|    if (i >= \{workers}u) return;
    $|    uint lane = i % \{lanes}u, stripe = i / \{lanes}u;
    $|    uint j = \{src.metal_position("lane")};
    $|    uint base = \{dst.metal_position("lane")};
    $|    for (uint k = 0; k < \{grid.shape[axis]}u; ++k, j += \{src.strides[axis]}u) {
    $|        uint row = ids[index_at(j)];
    $|        if (\{self.used_row()} && row % \{stripes}u == stripe) out[base + row * \{dst.strides[axis]}u] += v[j];
    $|    }
    $|}
  { source, groups: (workers - 1) / 256 + 1, threads: 256, }
}
