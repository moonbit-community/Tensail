///|
/// Model each convolution as a per-group product. A SIMD group owns up to
/// 32 channels by 32 columns. Form only the current pair of eight-wide
/// fragments, never the full im2col matrix. Accumulators stay Float32.
fn Conv2d::tile_shader(
  self : Conv2d,
  result : ConvResult,
  a : DType,
  b : DType,
  tail : Epilogue,
  simd : Bool,
  parts : Int32,
) -> Shader? {
  guard simd && a == b else { return None }
  let { h, w, groups, .. } = self
  let ci = self.filters[1]
  let co = self.filters[0] / groups
  let area = h.kernel * w.kernel
  let pixels = h.count * w.count
  let plane = h.size * w.size
  let (rows, cols, count, depth) = match result {
    Features => (co, pixels, self.image[0] * groups, ci * area)
    Image => (ci, plane, self.image[0] * groups, co * area)
    Filters => (co, ci * area, groups * parts, self.image[0] * pixels)
  }
  guard rows >= 16 && cols >= 16 && depth >= 8 else { return None }
  let height = if rows >= 32 { 32 } else { 16 }
  let across = (cols - 1) / 32 + 1
  let tiles = ((rows - 1) / height + 1) * across
  let storage = a.matrix_type()
  // For dW the reduction runs over batch and output pixels. For the
  // other contractions each column owns a pixel, and k selects the tap.
  let (spatial, tap, batch) = if result is Filters {
    ("k % \{pixels}u", "column", "(k / \{pixels}u * \{groups}u + g)")
  } else {
    ("column", "k", "batch")
  }
  let input = if result is Image { self.features } else { self.image }
  let channels = input[1] / groups
  let span = input[2] * input[3]
  let width = input[3]
  let coords = if result is Image {
    (
      $|uint dy = p / \{w.size}u + \{h.pad}u - ky * \{h.dilation}u;
      $|uint dx = p % \{w.size}u + \{w.pad}u - kx * \{w.dilation}u;
      $|uint sy = dy / \{h.step}u, sx = dx / \{w.step}u;
      $|bool valid = sy < \{h.count}u && sx < \{w.count}u
      $|             && dy % \{h.step}u == 0 && dx % \{w.step}u == 0;
    )
  } else {
    (
      $|uint sy = \{h.sample_position("p / \{w.count}u","ky")};
      $|uint sx = \{w.sample_position("p % \{w.count}u","kx")};
      $|bool valid = sy < \{h.size}u && sx < \{w.size}u;
    )
  }
  let start = if parts == 1 { "0u" } else { "batch / \{groups}u * 8u" }
  // Aligned feature and filter products can read the left fragment
  // directly. Transposed taps or partial fragments need staging.
  let aligned = rows % height == 0
  let (store_left, load_left) = if aligned &&
    result is Filters &&
    pixels % 8 == 0 {
    (
      "",
      "simdgroup_load(lhs[r], a1+((t / \{pixels}u * \{groups}u + g) * \{co}u + row + 8u*r) * \{pixels}u + t % \{pixels}u, \{pixels});",
    )
  } else if aligned && result is Features && depth % 8 == 0 {
    (
      "",
      "simdgroup_load(lhs[r], a1+ (g * \{co}u + row + 8u*r)*\{depth}u + t, \{depth});",
    )
  } else {
    let index = match result {
      Features => "(g * \{co}u + channel) * \{ci * area}u + k"
      Filters => "(\{batch} * \{co}u + channel) * \{pixels}u + p"
      Image =>
        "((g * \{co}u + ic) * \{ci}u + channel) * \{area}u + k % \{area}u"
    }
    let stage =
      $|uint weight_index = \{index};
      $|if (lane < \{height}u)
      $|    left[j * \{height}u + lane] = channel < \{rows}u && k < \{depth}u
      $|        ? a1[weight_index] : \{storage}(0);
    (
      stage,
      "simdgroup_load(lhs[r], left + r * 8u, \{height}, ulong2(0), true);",
    )
  }
  let fragments = height / 8
  let source =
    $|\{tail.header}
    $|#include <metal_simdgroup_matrix>
    $|kernel void tensail(device const \{storage} *a0 [[buffer(0)]],
    $|    device const \{storage} *a1 [[buffer(1)]], \{tail.bindings},
    $|    uint group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    $|    uint batch = group / \{tiles}u, tile = group % \{tiles}u, g = batch % \{groups}u;
    $|    uint row = tile / \{across}u * \{height}u, col = tile % \{across}u * 32u;
    $|    uint channel = row + lane, column = col + lane;
    $|    threadgroup \{storage} left[\{height * 8}], right[256];
    $|    uint firstRow = row, firstCol = col;
    $|    simdgroup_float8x8 sum[\{fragments}][4];
    $|    for (uint r = 0; r < \{fragments}u; ++r)
    $|        for (uint c = 0; c < 4; ++c)
    $|            sum[r][c] = make_filled_simdgroup_matrix<float,8,8>(0.0f);
    $|    for (uint t = \{start}; t < \{depth}u; t += \{parts * 8}u) {
    $|        for (uint j = 0; j < 8; ++j) {
    $|            uint k = t + j;
    $|            uint p = \{spatial}, q = \{tap};
    $|            uint ic = q / \{area}u, ky = q / \{w.kernel}u % \{h.kernel}u, kx = q % \{w.kernel}u;
    $|            \{coords}
    $|            uint image_index = (\{batch} * \{channels}u + ic) * \{span}u + sy * \{width}u + sx;
    $|            \{store_left}
    $|            right[j * 32u + lane] = valid && column < \{cols}u && k < \{depth}u ? a0[image_index] : \{storage}(0);
    $|        }
    $|        simdgroup_barrier(mem_flags::mem_threadgroup);
    $|        simdgroup_matrix<\{storage},8,8> lhs[\{fragments}], rhs[4];
    $|        for (uint r = 0; r < \{fragments}u; ++r)
    $|            \{load_left}
    $|        for (uint c = 0; c < 4; ++c)
    $|            simdgroup_load(rhs[c], right + c * 8u, 32);
    $|        simdgroup_barrier(mem_flags::mem_threadgroup);
    $|        for (uint r = 0; r < \{fragments}u; ++r)
    $|            for (uint c = 0; c < 4; ++c)
    $|                simdgroup_multiply_accumulate(sum[r][c], lhs[r], rhs[c], sum[r][c]);
    $|    }
    $|    \{tail.store_tile(rows,cols,height)}
    $|}
  Some({ source, groups: count * tiles, threads: 32, })
}
