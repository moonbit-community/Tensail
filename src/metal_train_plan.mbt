///|
/// Input slots of the joint VJP remain unchanged. Its gradient outputs feed
/// the reduction and optimizer directly in the same command buffer.
priv struct TrainingPlan {
  kernels : FixedArray[MetalHandle]
  capacities : Array[Int32]
  params : Int32
  index_limits : Array[Int32?]
  stochastic : Bool
}

///|
priv struct TrainingConfig {
  rule : MetalRule
  decay : Double
  interval : Int32
  limit : Double?
  batch : Int32
  params : Int32
}

///|
fn Specialization::training(
  self : Specialization,
  driver : MetalDriver,
  config : TrainingConfig,
) -> TrainingPlan raise TensorError {
  // Each trainer owns a private dynamic plan, with one immutable rule.
  if self.device is Some(Train(executable)) {
    return executable
  }
  let graph = self.plan.compile_metal(true, [], training=true)
  let stochastic = graph.plan.sites != 0
  let kernels = graph.kernels[:].to_owned()
  fn append(shader : Shader, slots : Array[Int32]) -> Unit raise TensorError {
    kernels.push(driver.kernel(shader, slots, kernels.length()))
  }
  let n = config.params
  let seed = config.batch + n
  let parts = seed + 1 + graph.capacities.length() + graph.index_limits.length()
  let moments = parts + 1
  let rate = moments + n * config.rule.moments()
  let control = rate + 1
  let next = control + 1
  let mut chunks = 0
  let updates = []
  for start = 0; start < n; start = start + UPDATE_GROUP {
    let sizes = []
    let norm = [seed, parts]
    let args = [seed, control, rate]
    for i in start..<(start + UPDATE_GROUP).min(n) {
      let index = config.batch + i
      let size = product(self.plan.nodes[index].shape)
      if size == 0 {
        continue
      }
      sizes.push(size)
      norm.push(graph.outputs[i + 1])
      args.append([index, graph.outputs[i + 1], next + i])
      for j in 0..<config.rule.moments() {
        args.push(moments + j * n + i)
        args.push(next + (j + 1) * n + i)
      }
    }
    if sizes.is_empty() {
      continue
    }
    let measure = gradient_norm_shader(sizes, chunks)
    guard measure.groups <= @int.MAX_VALUE / 2 - chunks else {
      raise ShapeError("gradient reduction workspace is too large")
    }
    chunks += measure.groups
    append(measure, norm)
    updates.push((sizes, args))
  }
  append(
    config.rule.control_shader(
      chunks,
      config.interval,
      config.limit,
      stochastic,
    ),
    [parts, graph.outputs[0], seed, rate, control],
  )
  for (sizes, args) in updates {
    append(config.rule.update_shader(sizes, config.decay), args)
  }
  let executable = {
    kernels: FixedArray::from_array(kernels),
    capacities: graph.capacities + [chunks * 2],
    params: n,
    index_limits: graph.index_limits,
    stochastic,
  }
  self.device = Some(Train(executable))
  executable
}

///|
/// Values are ordered as weights, then one block per moment. Only completed
/// snapshots can escape the trainer. A rejected candidate is simply dropped.
priv struct TrainingBuffers {
  values : Array[MetalTensor]
  control : MetalHandle
}

///|
fn TrainingBuffers::allocate_like(
  self : TrainingBuffers,
  driver : MetalDriver,
) -> TrainingBuffers raise TensorError {
  let values = self.values.map(x => {
    ..x,
    data: driver.buffer(product(x.shape)),
  })
  { values, control: driver.buffer(CONTROL_WORDS), }
}

///|
fn TrainingPlan::submit(
  self : TrainingPlan,
  driver : MetalDriver,
  batch : Array[MetalTensor],
  indices : Array[MetalIndices],
  current : TrainingBuffers,
  next : TrainingBuffers,
  scratch : Array[(Int32, MetalHandle)],
  rate : MetalTensor,
) -> MetalHandle raise TensorError {
  let slots = batch.map(x => x.data)
  for x in current.values[:self.params] {
    slots.push(x.data)
  }
  slots.push(current.control)
  // A run can switch shapes. Grow only the affected slots. The native
  // command keeps a lease on the previous buffer until it completes.
  for i, size in self.capacities {
    if i == self.capacities.length() - 1 {
      // Index bindings follow the VJP's scratch space and precede the norm workspace.
      for ids in indices {
        slots.push(ids.data)
      }
    }
    if i == scratch.length() {
      scratch.push((size, driver.buffer(size)))
    } else if scratch[i].0 < size {
      scratch[i] = (size, driver.buffer(size))
    }
    slots.push(scratch[i].1)
  }
  for m in current.values[self.params:] {
    slots.push(m.data)
  }
  slots.push(rate.data)
  slots.push(next.control)
  for x in next.values {
    slots.push(x.data)
  }
  driver.dispatch(self.kernels, FixedArray::from_array(slots))
}
