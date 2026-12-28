///|
/// Stateless key for one execution of a stochastic plan. Reuse the key
/// to reproduce the same draws, or advance it before the next replay.
#derive(Debug, Eq)
pub struct RandomKey {
  seed : UInt64
  counter : UInt64
}

///|
/// Start a reproducible simulation stream. The counter counts invocations,
/// independent of tensor sizes, scheduling, or the number of fused kernels.
pub fn RandomKey::RandomKey(
  seed : UInt64,
  counter~ : UInt64 = 0UL,
) -> RandomKey {
  { seed, counter, }
}

///|
/// Advance by a number of invocations, modulo 2^64.
pub fn RandomKey::advance(self : RandomKey, by~ : UInt64 = 1UL) -> RandomKey {
  { ..self, counter: self.counter + by, }
}

///|
fn Plan::check_key(self : Plan, key : RandomKey?) -> Unit raise TensorError {
  guard self.sites == 0 || key is Some(_) else {
    raise InvalidArgument("supply a RandomKey for a stochastic plan")
  }
}

///|
/// Philox4x32-10. Partition the 128-bit counter by four-element block,
/// graph site and invocation. A pullback uses exactly its forward site.
fn RandomKey::block(
  self : RandomKey,
  site : UInt32,
  block : UInt32,
) -> (UInt32, UInt32, UInt32, UInt32) {
  let mut x = block
  let mut y = site
  let mut z = self.counter.to_uint()
  let mut w = (self.counter >> 32).to_uint()
  let mut k = self.seed.to_uint()
  let mut l = (self.seed >> 32).to_uint()
  for _ in 0..<10 {
    let a = x.to_uint64() * 0xD2511F53UL
    let b = z.to_uint64() * 0xCD9E8D57UL
    x = (b >> 32).to_uint() ^ y ^ k
    z = (a >> 32).to_uint() ^ w ^ l
    y = b.to_uint()
    w = a.to_uint()
    k += 0x9E3779B9U
    l += 0xBB67AE85U
  }
  (x, y, z, w)
}

///|
priv enum Draw {
  Uniform(Double, Double)
  Normal(Double, Double)
  Drop(Double)
}

///|
fn random_uniform(word : UInt32) -> Double {
  (word >> 8).to_double() / 16777216.0
}

///|
fn drop_cutoff(p : Double) -> UInt32 {
  (p * 4294967296.0).to_uint()
}

///|
fn Draw::sample(
  self : Draw,
  key : RandomKey,
  site : Int32,
  shape : Array[Int32],
  dtype : DType,
  input : Tensor?,
) -> Tensor raise TensorError {
  let out = allocate_filled(shape, 0.0, dtype~)
  let n = out.numel()
  let blocks = n / 4 + (if n % 4 == 0 { 0 } else { 1 })
  for block in 0..<blocks {
    let i = block * 4
    let (a, b, c, d) = key.block(
      site.reinterpret_as_uint(),
      block.reinterpret_as_uint(),
    )
    match self {
      Normal(mean, std) => {
        fn pair(j : Int32, x : UInt32, y : UInt32) -> Unit {
          let r = (-2.0 * @math.ln(1.0 - random_uniform(x))).sqrt() * std
          let theta = 2.0 * @math.PI * random_uniform(y)
          out.buf.write(j, mean + r * @math.cos(theta))
          if j + 1 < out.numel() {
            out.buf.write(j + 1, mean + r * @math.sin(theta))
          }
        }
        pair(i, a, b)
        if i + 2 < out.numel() {
          pair(i + 2, c, d)
        }
      }
      _ =>
        for lane in 0..<4 {
          let j = i + lane
          if j >= out.numel() {
            break
          }
          let word = random_lane((a, b, c, d), lane)
          match self {
            Uniform(low, width) =>
              out.buf.write(j, low + width * random_uniform(word))
            Drop(p) =>
              if word >= drop_cutoff(p) {
                let x = input.unwrap()
                out.buf.write(
                  j,
                  x.buf.read(x.layout.position(j)) * (1.0 / (1.0 - p)),
                )
              }
            Normal(_) => abort("normal draws use pairs")
          }
        }
    }
  }
  match input {
    Some(x) =>
      out.with_parent(x, g => self.sample(key, site, shape, dtype, Some(g)))
    None => out
  }
}

///|
/// Keep the upper half of the site space for bounded integer draws.
/// Inlining a pruned graph can reserve more sites than it has live nodes.
fn Graph::reserve_sites(self : Graph, n : Int32) -> Int32 raise TensorError {
  guard self.sites <= @int.MAX_VALUE - n else {
    raise InvalidArgument("random site limit exceeded")
  }
  let base = self.sites
  self.sites += n
  base
}

///|
fn Graph::random(
  self : Graph,
  shape : Array[Int32],
  draw : Draw,
  args : Array[Int32],
) -> Expr raise TensorError {
  if product(shape) == 0 {
    return self.record(Fill(0.0), [], shape)
  }
  let site = self.reserve_sites(1)
  self.record(Random(site, draw), args, shape)
}

///|
fn uniform_range(low : Double, high : Double) -> Draw raise TensorError {
  let width = high - low
  guard width.is_finite() && width > 0.0 else {
    raise InvalidArgument("uniform range must have positive finite width")
  }
  Uniform(low, width)
}

///|
fn normal_range(mean : Double, std : Double) -> Draw raise TensorError {
  guard mean.is_finite() && std.is_finite() && std >= 0.0 else {
    raise InvalidArgument(
      "expected a finite mean and nonnegative finite standard deviation",
    )
  }
  Normal(mean, std)
}

///|
/// Uniform samples from [low, high), rounded to execution precision.
pub fn Graph::rand(
  self : Graph,
  shape : ArrayView[Int32],
  low~ : Double = 0.0,
  high~ : Double = 1.0,
) -> Expr raise TensorError {
  ignore(checked_numel(shape))
  self.random(shape.to_owned(), uniform_range(low, high), [])
}

///|
/// Independent normal samples. A zero standard deviation is allowed.
pub fn Graph::randn(
  self : Graph,
  shape : ArrayView[Int32],
  mean~ : Double = 0.0,
  std~ : Double = 1.0,
) -> Expr raise TensorError {
  ignore(checked_numel(shape))
  self.random(shape.to_owned(), normal_range(mean, std), [])
}

///|
fn check_dropout(p : Double) -> Unit raise TensorError {
  guard p >= 0 && p < 1 else {
    raise InvalidArgument("dropout probability must be in [0, 1)")
  }
}

///|
/// Inverted dropout. The joint VJP recomputes the same mask from the key.
pub fn Expr::dropout(self : Expr, p : Double) -> Expr raise TensorError {
  check_dropout(p)
  if p == 0 || product(self.dims()) == 0 {
    return self
  }
  self.graph.random(self.dims(), Drop(p), [self.id])
}

///|
/// Eager dropout uses the supplied PCG stream. During capture the stream
/// is untouched and the plan instead requires a RandomKey at execution.
pub fn Tensor::dropout(
  self : Tensor,
  p : Double,
  rng? : @random.Rand,
) -> Tensor raise TensorError {
  check_dropout(p)
  if p == 0 {
    return self
  }
  if recording.val is Some(r) {
    let expr = r.require(self).dropout(p)
    return r.placeholder(expr)
  }
  let samples = rand(self.layout.shape, rng?, dtype=F64)
  let drop = samples.lt(scalar(p, dtype=F64))
  self.masked_fill(drop, 0.0).scale(1.0 / (1.0 - p))
}

///|
/// A tracing sample carries shape and precision only. Never draw from
/// a host stream or bake sample data into a device program.
fn Recorder::random(
  self : Recorder,
  shape : ArrayView[Int32],
  draw : Draw,
  dtype : DType,
  rng : @random.Rand?,
  requires_grad : Bool,
) -> Tensor raise TensorError {
  if rng is Some(_) || dtype != self.dtype() || requires_grad {
    capture_forbidden(
      "captured random draws require the plan dtype, no eager generator and no leaf tracking",
    )
  }
  ignore(checked_numel(shape))
  self.placeholder(self.graph.random(shape.to_owned(), draw, []))
}

///|
const INTEGER_SITE : UInt32 = 0x80000000U

///|
/// Lemire's multiply-high sampler. Discard the short prefix of the low
/// word so every integer in the requested interval has equally many inputs.
fn integer_interval(
  low : Int32,
  high : Int32,
) -> (UInt32, UInt32) raise TensorError {
  guard low < high else { raise InvalidArgument("randint expects low < high") }
  let width = high.reinterpret_as_uint() - low.reinterpret_as_uint()
  (width, (0U - width) % width)
}

///|
fn random_lane(
  words : (UInt32, UInt32, UInt32, UInt32),
  lane : Int32,
) -> UInt32 {
  match lane {
    0 => words.0
    1 => words.1
    2 => words.2
    _ => words.3
  }
}

///|
/// Uniform Int32 indices in [low, high). Rejections retry just that
/// coordinate, so neighboring draws never depend on execution order.
pub fn RandomKey::randint(
  self : RandomKey,
  shape : ArrayView[Int32],
  high : Int32,
  low~ : Int32 = 0,
) -> Indices raise TensorError {
  capture_forbidden("pass sampled indices to capture_indexed")
  let (width, threshold) = integer_interval(low, high)
  let n = checked_numel(shape)
  let data = FixedArray::make(n, 0)
  let mut first = (0U, 0U, 0U, 0U)
  for i in 0..<n {
    let block = (i / 4).reinterpret_as_uint()
    let lane = i % 4
    if lane == 0 {
      first = self.block(INTEGER_SITE, block)
    }
    let mut word = random_lane(first, lane)
    let mut site = INTEGER_SITE
    while true {
      let wide = word.to_uint64() * width.to_uint64()
      if wide.to_uint() >= threshold {
        data[i] = (low.reinterpret_as_uint() + (wide >> 32).to_uint()).reinterpret_as_int()
        break
      }
      site += 1U
      word = random_lane(self.block(site, block), lane)
    }
  }
  { data, layout: Layout::dense(shape.to_owned()), }
}
