///|
/// Fold gathers all overlapping taps at each pixel. Each output is written
/// once, including pixels skipped by the sampling stride.
fn patch_shader(h : Window, w : Window, fold : Bool, size : Int32) -> Shader {
  let area = h.kernel * w.kernel
  let image = h.size * w.size
  let cols = h.count * w.count
  let body = if fold {
    (
      $|uint plane = i / \{image}u;
      $|uint y = i / \{w.size}u % \{h.size}u, x = i % \{w.size}u;
      $|float total = 0.0f;
      $|for (uint ky = 0; ky < \{h.kernel}u; ++ky) {
      $|    \{h.reverse_position("y", "ky", "sy")}
      $|    for (uint kx = 0; kx < \{w.kernel}u; ++kx) {
      $|        \{w.reverse_position("x", "kx", "sx")}
      $|        uint tap = (plane * \{h.kernel}u + ky) * \{w.kernel}u + kx;
      $|        total += a0[tap * \{cols}u + sy * \{w.count}u + sx];
      $|    }
      $|}
      $|out[i] = total;
    )
  } else {
    (
      $|uint tap = i / \{cols}u, plane = tap / \{area}u;
      $|uint ky = tap / \{w.kernel}u % \{h.kernel}u, kx = tap % \{w.kernel}u;
      $|uint y = \{h.sample_position("i / \{w.count}u % \{h.count}u", "ky")};
      $|uint x = \{w.sample_position("i % \{w.count}u", "kx")};
      $|out[i] = y < \{h.size}u && x < \{w.size}u
      $|    ? a0[plane * \{image}u + y * \{w.size}u + x] : 0.0f;
    )
  }
  let source =
    $|\{METAL_PRELUDE}
    $|kernel void tensail(\{metal_arguments(1)}, uint i [[thread_position_in_grid]]) {
    $|    if (i >= \{size}u) return;
    $|    \{body}
    $|}
  { source, groups: (size - 1) / 256 + 1, threads: 256, }
}

///|
/// The reverse map visits just the output rectangles containing this
/// input pixel. Max pooling reconstructs the winner in the same order as
/// the forward pass without saving an integer grid for each layer.
fn pool_shader(
  h : Window,
  w : Window,
  op : Pool,
  backward : Bool,
  n : Int32,
) -> Shader {
  let bounds =
    $|int y0 = int(oy * \{h.step}u) - \{h.pad};
    $|int x0 = int(ox * \{w.step}u) - \{w.pad};
    $|uint top = uint(max(y0, 0)), left = uint(max(x0, 0));
    $|uint bottom = uint(min(y0 + \{h.kernel}, \{h.size}));
    $|uint right = uint(min(x0 + \{w.kernel}, \{w.size}));
  let input = if backward { "a1" } else { "a0" }
  let compute = match op {
    Maximum => {
      let update = if backward {
        "if (best == i) total += a0[j];"
      } else {
        "total = best_value;"
      }
      (
        $|uint best = base + top * \{w.size}u + left;
        $|float best_value = \{input}[best];
        $|for (uint y = top; y < bottom; ++y)
        $|    for (uint x = left; x < right; ++x) {
        $|        uint pos = base + y * \{w.size}u + x;
        $|        float value = \{input}[pos];
        $|        if (value > best_value || isnan(value)) { best_value = value; best = pos; }
        $|    }
        $|\{update}
      )
    }
    Average(pad) => {
      let divisor = if pad {
        metal_literal(h.kernel.to_double() * w.kernel.to_double())
      } else {
        "float((bottom - top) * (right - left))"
      }
      if backward {
        "total += a0[j] / \{divisor};"
      } else {
        (
          $|for (uint y = top; y < bottom; ++y)
          $|    for (uint x = left; x < right; ++x)
          $|        total += a0[base + y * \{w.size}u + x];
          $|total /= \{divisor};
        )
      }
    }
  }
  let body = if backward {
    (
      $|uint plane = i / \{h.size * w.size}u;
      $|uint base = plane * \{h.size * w.size}u;
      $|uint py = i / \{w.size}u % \{h.size}u + \{h.pad}u, px = i % \{w.size}u + \{w.pad}u;
      $|uint by = py < \{h.kernel}u ? 0u : (py - \{h.kernel}u) / \{h.step}u + 1u;
      $|uint bx = px < \{w.kernel}u ? 0u : (px - \{w.kernel}u) / \{w.step}u + 1u;
      $|for (uint oy = by; oy < min(py / \{h.step}u + 1u, \{h.count}u); ++oy)
      $|    for (uint ox = bx; ox < min(px / \{w.step}u + 1u, \{w.count}u); ++ox) {
      $|        uint j = (plane * \{h.count}u + oy) * \{w.count}u + ox;
      $|        \{bounds}
      $|        \{compute}
      $|    }
    )
  } else {
    (
      $|uint base = i / \{h.count * w.count}u * \{h.size * w.size}u;
      $|uint oy = i / \{w.count}u % \{h.count}u, ox = i % \{w.count}u;
      $|\{bounds}
      $|\{compute}
    )
  }
  let argc = if backward && op is Maximum { 2 } else { 1 }
  let source =
    $|\{METAL_PRELUDE}
    $|kernel void tensail(\{metal_arguments(argc)}, uint i [[thread_position_in_grid]]) {
    $|    if (i >= \{n}u) return;
    $|    float total = 0;
    $|    \{body}
    $|    out[i] = total;
    $|}
  { source, groups: (n - 1) / 256 + 1, threads: 256, }
}
