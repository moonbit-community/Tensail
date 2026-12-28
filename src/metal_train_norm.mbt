///|
/// Measure a chunk in units of its largest magnitude. A finite gradient
/// can overflow a Float32 square even when its norm fits. Keep both
/// factors until the clip coefficient has been computed.
const NORM_CHUNK : Int32 = 1024

///|
fn gradient_norm_shader(sizes : Array[Int32], offset : Int32) -> Shader {
  let threads = 256
  let items = NORM_CHUNK / threads
  let (args, select, groups) = parameter_grid(sizes, NORM_CHUNK, 2, [
    ("grad", false),
  ])
  let source =
    $|\{METAL_PRELUDE}
    $|\{metal_collective(threads, true)}
    $|\{metal_collective(threads, false)}
    $|kernel void tensail(device const float &scale [[buffer(0)]],
    $|    device float2 *out [[buffer(1)]], \{args}
    $|    uint group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    $|    uint lanes [[threads_per_simdgroup]]) {
    $|    threadgroup float partial[\{threads}];
    $|    \{select}
    $|    float values[\{items}], peak = 0;
    $|    for (uint j = 0; j < \{items}u; ++j) {
    $|        uint i = local_group * \{NORM_CHUNK}u + j * \{threads}u + tid;
    $|        float g = i < size ? grad[i] / scale : 0;
    $|        values[j] = g;
    $|        peak = isfinite(g) ? max(peak, abs(g)) : INFINITY;
    $|    }
    $|    peak = block_max(peak, tid, lanes, partial);
    $|    float squares = 0;
    $|    if (peak > 0 && isfinite(peak)) {
    $|        for (uint j = 0; j < \{items}u; ++j) {
    $|            float v = values[j] / peak;
    $|            squares += v * v;
    $|        }
    $|    }
    $|    float total = block_sum(squares, tid, lanes, partial);
    $|    if (tid == 0) out[\{offset}u + group] = float2(peak, total);
    $|}
  { source, groups, threads, }
}
