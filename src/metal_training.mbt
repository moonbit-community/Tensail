///|
/// The graph, cache and device state are private to one optimizer session.
/// Its source module is only consulted during shape specialization.
#internal(optim, "Use Optimizer::metal")
struct MetalTraining {
  driver : MetalDriver
  config : TrainingConfig
  program : DynamicPlan
  mut rate : MetalTensor
  mut lr : Double
  mut state : TrainingBuffers
  mut key : RandomKey?
}

///|
/// Pipeline depth limits memory use independently of the run length.
const TRAIN_IN_FLIGHT : Int32 = 3

///|
#internal(optim, "Use MetalTrainer::step")
pub struct TrainingReport {
  step : Int32
  good : Int32
  scale : Double
  loss : Double
  norm : Double
  clip : Double
}

///|
fn initial_control(
  driver : MetalDriver,
  step : Int32,
  scale : Double,
  good : Int32,
  key : RandomKey?,
) -> MetalHandle raise TensorError {
  let words = FixedArray::make(CONTROL_WORDS, (0 : Float))
  words[0] = Float::from_double(scale)
  words[1] = Float::reinterpret_from_uint(step.reinterpret_as_uint())
  words[2] = Float::reinterpret_from_uint(good.reinterpret_as_uint())
  if key is Some(k) {
    k.store(words, KEY_OFFSET)
  }
  let control = (driver.upload)(words, 0, words.length())
  guard (driver.valid)(control) else {
    raise DeviceError("Metal training state upload failed")
  }
  control
}

///|
fn read_report(
  driver : MetalDriver,
  control : MetalHandle,
  limit : Double?,
) -> TrainingReport raise TensorError {
  let data = raw_floats(8)
  guard (driver.download)(control, data) else {
    raise DeviceError("Metal training report download failed")
  }
  let errors = data[7].reinterpret_as_uint()
  if (errors & TRAIN_OVERFLOW) != 0U {
    raise InvalidArgument("step counter overflow")
  }
  if (errors & TRAIN_BAD_GRAD) != 0U {
    raise GradientError("nonfinite gradient norm")
  }
  if (errors & TRAIN_BAD_LOSS) != 0U {
    raise GradientError("nonfinite training loss")
  }
  if (errors & TRAIN_BAD_UPDATE) != 0U {
    raise GradientError("nonfinite optimizer update")
  }
  let peak = data[4].to_double()
  let norm = if peak.is_finite() { peak * data[5].to_double() } else { peak }
  {
    scale: data[0].to_double(),
    step: data[1].reinterpret_as_uint().reinterpret_as_int(),
    good: data[2].reinterpret_as_uint().reinterpret_as_int(),
    loss: data[3].to_double(),
    norm,
    clip: if data[6] == 0 && limit is Some(bound) {
      // The kernel used a normalized gradient instead of a Float32 multiplier.
      bound / (norm + 1.0e-6)
    } else {
      data[6].to_double()
    },
  }
}

///|
/// Bind the current trainable leaves by identity while tracing. A cold
/// signature uses shape-only zero samples, never a device read. The joint
/// program takes data, Float32 parameters and a scalar loss scale in order.
#internal(optim, "Use Optimizer::metal")
pub fn metal_training(
  spec : ArrayView[Array[Dim]],
  index_spec : ArrayView[Array[Dim]],
  loss : (Array[Tensor], Array[Indices]) -> Tensor raise TensorError,
  leaves : () -> Array[Tensor],
  slots : Array[Tensor],
  rule : MetalRule,
  lr~ : Double,
  decay~ : Double,
  step~ : Int32,
  scale~ : Double,
  good~ : Int32,
  interval~ : Int32,
  limit? : Double,
  autocast? : DType,
  key? : RandomKey,
  capacity~ : Int32,
) -> MetalTraining raise TensorError {
  let params = leaves()
  let n = params.length()
  let batch = spec.length()
  let contract = spec.to_owned()
  guard n > 0 && slots.length() == n * rule.moments() else {
    raise InvalidArgument("incorrect optimizer slot count")
  }
  for p in params {
    guard p.dtype() == F32 else {
      raise DTypeError("Metal training requires Float32 master parameters")
    }
    contract.push(p.shape().map(d => Fixed(d)))
  }
  for i, m in slots {
    guard m.dtype() == F32 && m.shape() == params[i % n].shape() else {
      raise InvalidArgument("incompatible optimizer slot")
    }
  }
  let forward = DynamicPlan::create(
    contract,
    capacity,
    signature => {
      let samples = Array::makei(batch, i => zeros(signature.shapes[i]))
      let grids : Array[Indices] = signature.index_shapes.map(shape => {
        data: FixedArray::make(product(shape), 0),
        layout: Layout::dense(shape),
      })
      samples.append(leaves())
      let plan = capture_indexed(samples, grids, (xs, ids) => {
        [loss(xs[:batch].to_owned(), ids)]
      })
      guard plan.input_shapes() == signature.shapes else {
        raise ShapeError("training parameter shapes changed during capture")
      }
      guard plan.output_shapes() == [[]] else {
        raise GradientError("Metal training expects one scalar loss")
      }
      plan
    },
    index_spec~,
  )
  let indices = Array::makei(n, i => batch + i)
  let joint = forward.with_gradients(indices, seed=[])
  let program = match autocast {
    Some(dtype) => joint.autocast(dtype)
    None => joint
  }
  let driver = require_metal()
  let control = initial_control(driver, step, scale, good, key)
  let values = (params + slots).map(x => x.detach().to_metal())
  {
    driver,
    config: { rule, decay, interval, limit, batch, params: n, },
    program,
    state: { values, control, },
    key,
    rate: scalar(lr).to_metal(),
    lr,
  }
}

///|
#internal(optim, "Use MetalTrainer::stats")
pub fn MetalTraining::stats(self : MetalTraining) -> CacheStats {
  self.program.stats()
}

///|
#internal(optim, "Use MetalTrainer::random_key")
pub fn MetalTraining::random_key(self : MetalTraining) -> RandomKey? {
  self.key
}

///|
#internal(optim, "Use MetalTrainer::parameters")
pub fn MetalTraining::values(self : MetalTraining) -> Array[MetalTensor] {
  self.state.values.copy()
}

///|
fn MetalTraining::prepare(
  self : MetalTraining,
  batch : Array[MetalTensor],
  indices : Array[MetalIndices],
) -> TrainingPlan raise TensorError {
  guard batch.length() == self.config.batch else {
    raise InvalidArgument("wrong number of training inputs")
  }
  let shapes = batch.map(x => {
    guard x.dtype == F32 else {
      raise DTypeError("expected Float32 training input")
    }
    x.shape
  })
  for p in self.state.values[:self.config.params] {
    shapes.push(p.shape)
  }
  shapes.push([])
  let entry = self.program.lookup(
    shapes,
    index_shapes=indices.map(x => x.shape),
  )
  entry.plan.check_key(self.key)
  let plan = entry.training(self.driver, self.config)
  entry.plan.check_indices(indices, plan.index_limits)
  plan
}

///|
/// Commands on the same queue can consume earlier candidates without
/// exposing them to the host. Bound in-flight leases, check every command
/// and publish only after reading the last, cumulative error flags.
#internal(optim, "Use MetalTrainer::run")
pub fn MetalTraining::run(
  self : MetalTraining,
  batches : ArrayView[Array[MetalTensor]],
  indices~ : ArrayView[Array[MetalIndices]] = [],
  lr~ : Double,
) -> TrainingReport raise TensorError {
  capture_forbidden("Metal training during capture")
  guard !batches.is_empty() else { raise InvalidArgument("empty training run") }
  guard indices.is_empty() || indices.length() == batches.length() else {
    raise InvalidArgument("expected one group of index inputs per batch")
  }
  if lr != self.lr {
    self.rate = scalar(lr).to_metal()
    self.lr = lr
  }
  let pending = []
  // A later shape or submission can fail after earlier work was queued.
  // Drain those leases before a retry without masking the original error.
  defer (for cmd in pending {
    self.driver.finish(cmd) catch {
      _ => ()
    }
  })
  let scratch = []
  let destinations = []
  let mut candidate = self.state
  let mut draws = 0UL
  for i, inputs in batches {
    // Snapshot bindings before a cache miss may call user code.
    let batch = inputs.copy()
    let grids = if indices.is_empty() { [] } else { indices[i].copy() }
    let plan = self.prepare(batch, grids)
    if plan.stochastic {
      draws += 1UL
    }
    if pending.length() >= TRAIN_IN_FLIGHT {
      self.driver.finish(pending.remove(0))
    }
    // Only the two private destinations rotate. Never reuse self.state,
    // which may still be visible to callers and is the rollback snapshot.
    // The Metal queue tracks reads and writes to these shared buffers.
    if i < 2 {
      destinations.push(self.state.allocate_like(self.driver))
    }
    let next = destinations[i % 2]
    let cmd = plan.submit(
      self.driver,
      batch,
      grids,
      candidate,
      next,
      scratch,
      self.rate,
    )
    candidate = next
    pending.push(cmd)
  }
  while !pending.is_empty() {
    self.driver.finish(pending.remove(0))
  }
  let report = read_report(self.driver, candidate.control, self.config.limit)
  self.state = candidate
  // A skipped scaled update still consumed its random draws. A hard
  // failure returned above and publishes neither control nor key.
  self.key = self.key.map(key => key.advance(by=draws))
  report
}
