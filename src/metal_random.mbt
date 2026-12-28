///|
fn RandomKey::store(
  self : RandomKey,
  words : FixedArray[Float],
  offset : Int32,
) -> Unit {
  words[offset] = Float::reinterpret_from_uint(self.seed.to_uint())
  words[offset + 1] = Float::reinterpret_from_uint((self.seed >> 32).to_uint())
  words[offset + 2] = Float::reinterpret_from_uint(self.counter.to_uint())
  words[offset + 3] = Float::reinterpret_from_uint(
    (self.counter >> 32).to_uint(),
  )
}

///|
fn RandomKey::upload(
  self : RandomKey,
  driver : MetalDriver,
) -> MetalHandle raise TensorError {
  let words = raw_floats(4)
  self.store(words, 0)
  let data = (driver.upload)(words, 0, 4)
  guard (driver.valid)(data) else {
    raise DeviceError("Metal random key upload failed")
  }
  data
}

///|
fn Step::stochastic(self : Step, plan : Plan) -> Bool {
  plan.sites > 0 && self.body.any(i => plan.nodes[i].op is Random(_))
}

///|
/// Bind one immutable key per execution, even for reductions that revisit
/// their input. The coordinate is always a logical element index.
fn metal_random(offset : Int32) -> String {
  (
    $|\{METAL_PRELUDE}
    $|inline uint4 random_block(device const uint *state, uint site, uint i) {
    $|    device const uint *p = state + \{offset}u;
    $|    uint2 k(p[0], p[1]);
    $|    uint4 v(i >> 2, site, p[2], p[3]);
    $|    constexpr uint2 multiplier(0xD2511F53u, 0xCD9E8D57u);
    $|    for (uint j = 0; j < 10; ++j) {
    $|        uint2 lo = v.xz * multiplier;
    $|        uint2 hi = mulhi(v.xz, multiplier);
    $|        uint2 bits = hi.yx ^ v.yw ^ k;
    $|        v = uint4(bits.x, lo.y, bits.y, lo.x);
    $|        k += uint2(0x9E3779B9u, 0xBB67AE85u);
    $|    }
    $|    return v;
    $|}
    $|inline float uniform01(uint word) {
    $|    return float(word >> 8) * (1.0f / 16777216.0f);
    $|}
    $|inline float standard_normal(uint4 v, uint i) {
    $|    uint j = i & 2u;
    $|    float r = precise::sqrt(-2.0f * precise::log(1.0f - uniform01(v[j])));
    $|    float angle = 6.283185307179586f * uniform01(v[j + 1u]);
    $|    return r * ((i & 1u) ? precise::sin(angle) : precise::cos(angle));
    $|}
  )
}

///|
fn Draw::metal_expr(self : Draw, site : Int32, x : String) -> String {
  let block = "random_block(stream, \{site}u, i)"
  let word = "\{block}[i & 3u]"
  match self {
    Uniform(low, width) =>
      "\{metal_literal(low)} + \{metal_literal(width)} * uniform01(\{word})"
    Normal(mean, std) =>
      "\{metal_literal(mean)} + \{metal_literal(std)} * standard_normal(\{block}, i)"
    Drop(p) =>
      "\{word} < \{drop_cutoff(p)}u ? 0.0f : \{x} * \{metal_literal(1.0 / (1.0 - p))}"
  }
}

///|
/// Generate the same indices as randint, resident on Metal. The only upload
/// is the key. Consumers validate the full [low, high) range before use.
pub fn RandomKey::randint_metal(
  self : RandomKey,
  shape : ArrayView[Int32],
  high : Int32,
  low~ : Int32 = 0,
) -> MetalIndices raise TensorError {
  capture_forbidden("Metal random sampling during capture")
  let (width, threshold) = integer_interval(low, high)
  let n = checked_numel(shape)
  let driver = require_metal()
  let output = driver.index_buffer(shape.to_owned(), low, high - 1)
  if n == 0 {
    return output
  }
  let source =
    $|\{metal_random(0)}
    $|kernel void tensail(device const uint *stream [[buffer(0)]],
    $|    device uint *out [[buffer(1)]], uint block [[thread_position_in_grid]]) {
    $|    uint i = block * 4u;
    $|    if (i >= \{n}u) return;
    $|    uint4 values = random_block(stream, \{INTEGER_SITE}u, i);
    $|    for (uint lane = 0; lane < 4u && i + lane < \{n}u; ++lane) {
    $|        uint word = values[lane], site = \{INTEGER_SITE}u;
    $|        while (word * \{width}u < \{threshold}u)
    $|            word = random_block(stream, ++site, i)[lane];
    $|        out[i + lane] = \{low.reinterpret_as_uint()}u + mulhi(word, \{width}u);
    $|    }
    $|}
  let shader = { source, groups: (n - 1) / 1024 + 1, threads: 256, }
  let kernel = driver.kernel(shader, [0, 1], 0)
  let cmd = driver.dispatch([kernel], [self.upload(driver), output.data])
  driver.finish(cmd)
  output
}
