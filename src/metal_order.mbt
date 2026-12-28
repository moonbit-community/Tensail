///|
/// Interpret a dense tensor as independent strided rows. Extremum indices
/// always prefer NaNs; sorting places NaNs last in ascending order.
priv struct Ranking {
  rows : Int32
  width : Int32
  pitch : Int32
  k : Int32
  descending : Bool
  nan_first : Bool
  dtype : DType
}

///|
fn Ranking::order(self : Ranking) -> String {
  let cmp = if self.descending { ">" } else { "<" }
  let nan = if self.nan_first { "isnan(a)" } else { "isnan(b)" }
  (
    $|\{METAL_PRELUDE}
    $|inline bool before(float a, uint i, float b, uint j) {
    $|    if (i == UINT_MAX || j == UINT_MAX) return i < j;
    $|    if (isnan(a) != isnan(b)) return \{nan};
    $|    if (a == b || isnan(a)) return i < j;
    $|    return a \{cmp} b;
    $|}
    $|inline uint base(uint row, uint width) {
    $|    return row / \{self.pitch}u * width * \{self.pitch}u + row % \{self.pitch}u;
    $|}
  )
}

///|
/// One group per row. Ties resolve by logical position even when competing
/// lanes saw the same extremum in different iterations.
fn Ranking::extreme(self : Ranking) -> Shader {
  let threads = row_threads(self.width)
  let (arg, value) = self.dtype.metal_operand(0, "start + j * \{self.pitch}u")
  let source =
    $|\{self.order()}
    $|kernel void tensail(\{arg}, device uint *out [[buffer(1)]],
    $|    uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    $|    threadgroup uint ids[\{threads}];
    $|    threadgroup float values[\{threads}];
    $|    uint start = base(row, \{self.width}u), best = UINT_MAX;
    $|    float v = 0;
    $|    for (uint j = lane; j < \{self.width}u; j += \{threads}u) {
    $|        float x = \{value};
    $|        if (before(x, j, v, best)) { v = x; best = j; }
    $|    }
    $|    values[lane] = v; ids[lane] = best;
    $|    for (uint d = \{threads/2}u; d > 0; d >>= 1) {
    $|        threadgroup_barrier(mem_flags::mem_threadgroup);
    $|        if (lane < d && before(values[lane+d], ids[lane+d], values[lane], ids[lane])) {
    $|            ids[lane] = ids[lane+d]; values[lane] = values[lane+d];
    $|        }
    $|    }
    $|    if (lane == 0) out[row] = ids[0];
    $|}
  { source, groups: self.rows, threads, }
}

///|
const RANK_TILE : Int32 = 256

///|
/// Only the first k candidates of a sorted run can enter the final top k.
/// Keep the last, possibly incomplete run packed. This also bounds every
/// scratch allocation by the size of the original input.
fn Ranking::candidates(self : Ranking, span : Int32) -> Int32 {
  self.width / span * self.k.min(span) + self.k.min(self.width % span)
}

///|
/// A bitonic network sorts fixed-size tiles. Padding lanes use an invalid
/// index that follows even NaNs and infinities, in either direction.
fn Ranking::tiles(self : Ranking) -> Shader {
  let mut threads = RANK_TILE
  while threads > 32 && threads / 2 >= self.width {
    threads /= 2
  }
  let blocks = (self.width - 1) / threads + 1
  let (arg, value) = self.dtype.metal_operand(0, "start + j * \{self.pitch}u")
  let dst = if blocks == 1 {
    "base(row, \{self.k}u) + lane * \{self.pitch}u"
  } else {
    "row * \{self.candidates(threads)}u + (group % \{blocks}u) * \{self.k.min(threads)}u + lane"
  }
  let source =
    $|\{self.order()}
    $|kernel void tensail(\{arg}, device uint *out [[buffer(1)]],
    $|    uint group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    $|    threadgroup uint ids[\{threads}];
    $|    threadgroup float values[\{threads}];
    $|    uint row = group / \{blocks}u, j = (group % \{blocks}u) * \{threads}u + lane;
    $|    uint start = base(row, \{self.width}u);
    $|    ids[lane] = j < \{self.width}u ? j : UINT_MAX;
    $|    values[lane] = j < \{self.width}u ? \{value} : 0;
    $|    for (uint span = 2; span <= \{threads}u; span <<= 1) {
    $|        for (uint d = span >> 1; d > 0; d >>= 1) {
    $|            threadgroup_barrier(mem_flags::mem_threadgroup);
    $|            uint peer = lane ^ d;
    $|            if (peer > lane) {
    $|                bool flip = (lane & span) != 0;
    $|                if (before(values[peer], ids[peer], values[lane], ids[lane]) != flip) {
    $|                    uint index = ids[peer]; float v = values[peer];
    $|                    ids[peer] = ids[lane]; values[peer] = values[lane];
    $|                    ids[lane] = index; values[lane] = v;
    $|                }
    $|            }
    $|        }
    $|    }
    $|    threadgroup_barrier(mem_flags::mem_threadgroup);
    $|    if (lane < \{self.k}u && j < \{self.width}u) out[\{dst}] = ids[lane];
    $|}
  { source, groups: blocks * self.rows, threads, }
}

///|
/// Find the merge rank of each surviving candidate by binary search in
/// the other sorted prefix. The original index breaks all ties, giving
/// distinct write positions and allowing both runs to scatter in parallel.
fn Ranking::merge(self : Ranking, span : Int32, last : Bool) -> Shader {
  let half = span.to_uint64()
  let pair = half * 2UL
  let blocks = (self.width - 1) / span / 2 + 1
  let run = self.k.min(span)
  let threads = row_threads(run)
  let (arg, value) = self.dtype.metal_operand(
    0,
    "start + item * \{self.pitch}u",
  )
  let (_, other) = self.dtype.metal_operand(0, "start + peer * \{self.pitch}u")
  let dst = if last {
    "base(row, \{self.k}u) + rank * \{self.pitch}u"
  } else {
    "row * \{self.candidates(span*2)}u + (group % \{blocks}u) * \{self.k.min(span*2)}u + rank"
  }
  let source =
    $|\{self.order()}
    $|kernel void tensail(\{arg}, device const uint *src [[buffer(1)]],
    $|    device uint *out [[buffer(2)]], uint group [[threadgroup_position_in_grid]],
    $|    uint lane [[thread_index_in_threadgroup]]) {
    $|    uint row = group / \{blocks}u, begin = (group % \{blocks}u) * \{pair}u;
    $|    uint start = base(row, \{self.width}u);
    $|    uint a = min(\{run}u, \{self.width}u - begin);
    $|    uint b = min(\{run}u, \{self.width}u - min(\{self.width}u, begin + \{half}u));
    $|    uint offset = row * \{self.candidates(span)}u + (group % \{blocks}u) * 2u * \{run}u;
    $|    for (uint j = lane; j < a + b; j += \{threads}u) {
    $|        bool left = j < a;
    $|        uint pos = left ? j : j - a;
    $|        uint item = src[offset + (left ? 0 : \{run}u) + pos];
    $|        float v = \{value};
    $|        uint lo = 0, hi = left ? b : a;
    $|        while (lo < hi) {
    $|            uint mid = (lo + hi) >> 1;
    $|            uint peer = src[offset + (left ? \{run}u : 0) + mid];
    $|            if (before(\{other}, peer, v, item)) lo = mid + 1;
    $|            else hi = mid;
    $|        }
    $|        uint rank = pos + lo;
    $|        if (rank < \{self.k}u) out[\{dst}] = item;
    $|    }
    $|}
  { source, groups: self.rows * blocks, threads, }
}

///|
/// Gather selected words without converting compact values to floats.
fn Ranking::values(self : Ranking) -> Shader {
  let word = if self.dtype == F32 { "uint" } else { "ushort" }
  let n = self.rows * self.k
  let source =
    $|\{METAL_PRELUDE}
    $|kernel void tensail(device const \{word} *x [[buffer(0)]], device const uint *ids [[buffer(1)]],
    $|    device \{word} *out [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    $|    if (i >= \{n}u) return;
    $|    out[i] = x[(i / \{self.k*self.pitch}u * \{self.width}u + ids[i]) * \{self.pitch}u + i % \{self.pitch}u];
    $|}
  { source, groups: (n - 1) / 256 + 1, threads: 256, }
}

///|
/// Produce a dense index buffer. A large sort rotates two scratch buffers,
/// regardless of the number of merge levels, in one command buffer.
fn Ranking::run(
  self : Ranking,
  x : MetalTensor,
  shape : Array[Int32],
  values : Bool,
) -> (MetalIndices, MetalTensor?) raise TensorError {
  capture_forbidden("Metal selection during capture")
  let driver = require_metal()
  let n = product(shape)
  let indices = driver.index_buffer(shape, 0, self.width - 1)
  let result : MetalTensor? = if values {
    let size = if x.dtype == F32 { n } else { n / 2 + n % 2 }
    Some({ data: driver.buffer(size), shape, dtype: x.dtype, })
  } else {
    None
  }
  if n == 0 {
    return (indices, result)
  }
  let buffers = [x.data, indices.data]
  let kernels = []
  fn append(shader : Shader, slots : Array[Int32]) -> Unit raise TensorError {
    kernels.push(driver.kernel(shader, slots, kernels.length()))
  }
  if self.k == 1 {
    append(self.extreme(), [0, 1])
  } else if self.width <= RANK_TILE {
    append(self.tiles(), [0, 1])
  } else {
    let mut span = RANK_TILE
    buffers.push(driver.buffer(self.rows * self.candidates(span)))
    append(self.tiles(), [0, 2])
    let mut src = 2
    while span < self.width {
      let last = span >= self.width - span
      let dest = if last { 1 } else { 5 - src }
      if dest == buffers.length() {
        buffers.push(driver.buffer(self.rows * self.candidates(span * 2)))
      }
      append(self.merge(span, last), [0, src, dest])
      if last {
        break
      }
      src = dest
      span *= 2
    }
  }
  if result is Some(t) {
    let dest = buffers.length()
    buffers.push(t.data)
    append(self.values(), [0, 1, dest])
  }
  let cmd = driver.dispatch(
    FixedArray::from_array(kernels),
    FixedArray::from_array(buffers),
  )
  driver.finish(cmd)
  (indices, result)
}

///|
fn MetalTensor::arg_extreme(
  self : MetalTensor,
  axis : Int32?,
  keepdim : Bool,
  largest : Bool,
) -> MetalIndices raise TensorError {
  let plan = reduction(
    Layout::dense(self.shape),
    selected_axes(self.shape.length(), axis),
  )
  guard plan.inner.len > 0 else {
    raise ShapeError("no index for an empty reduction")
  }
  let shape = if keepdim { plan.keep } else { plan.outer.shape }
  let rank : Ranking = {
    rows: plan.outer.len,
    width: plan.inner.len,
    pitch: plan.inner.run().1,
    k: 1,
    descending: largest,
    nan_first: true,
    dtype: self.dtype,
  }
  rank.run(self, shape, false).0
}

///|
/// First maximum index on Metal. Omit axis for a flat logical index.
pub fn MetalTensor::argmax(
  self : MetalTensor,
  axis? : Int32,
  keepdim~ : Bool = false,
) -> MetalIndices raise TensorError {
  self.arg_extreme(axis, keepdim, true)
}

///|
/// First minimum index on Metal. Both extrema prefer the first NaN.
pub fn MetalTensor::argmin(
  self : MetalTensor,
  axis? : Int32,
  keepdim~ : Bool = false,
) -> MetalIndices raise TensorError {
  self.arg_extreme(axis, keepdim, false)
}

///|
fn MetalTensor::ranked(
  self : MetalTensor,
  axis : Int32,
  k : Int32?,
  descending : Bool,
  values : Bool,
) -> (MetalIndices, MetalTensor?) raise TensorError {
  let a = axis_index(axis, self.shape.length())
  let width = self.shape[a]
  let k = k.unwrap_or(width)
  guard k >= 0 && k <= width else {
    raise InvalidArgument(
      "selection count must lie between zero and the axis size",
    )
  }
  let shape = self.shape.copy()
  shape[a] = k
  let rank : Ranking = {
    rows: product(shape[:a]) * product(shape[a + 1:]),
    width,
    pitch: product(shape[a + 1:]),
    k,
    descending,
    nan_first: descending,
    dtype: self.dtype,
  }
  rank.run(self, shape, values)
}

///|
/// Stable top-k on a device axis. The values keep the source precision.
pub fn MetalTensor::topk(
  self : MetalTensor,
  k : Int32,
  axis~ : Int32 = -1,
  largest~ : Bool = true,
) -> (MetalTensor, MetalIndices) raise TensorError {
  let (indices, values) = self.ranked(axis, Some(k), largest, true)
  (values.unwrap(), indices)
}

///|
/// Stable source positions. Ascending order places NaNs last.
pub fn MetalTensor::argsort(
  self : MetalTensor,
  axis~ : Int32 = -1,
  descending~ : Bool = false,
) -> MetalIndices raise TensorError {
  self.ranked(axis, None, descending, false).0
}

///|
/// Stable sorted values and source positions. Both outputs stay on Metal.
pub fn MetalTensor::sort(
  self : MetalTensor,
  axis~ : Int32 = -1,
  descending~ : Bool = false,
) -> (MetalTensor, MetalIndices) raise TensorError {
  let (indices, values) = self.ranked(axis, None, descending, true)
  (values.unwrap(), indices)
}
