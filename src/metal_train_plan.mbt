///|
/// Input slots of the joint VJP remain unchanged. Its gradient outputs feed
/// the reduction and optimizer directly in the same command buffer.
priv struct TrainingPlan {
  kernels : FixedArray[MetalHandle]
  capacities : Array[Int32]
  chunks : Int32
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
  let graph = self.plan.metal()
  let kernels = graph.kernels[:].to_owned()
  fn append(shader : Shader, slots : Array[Int32]) -> Unit raise TensorError {
    kernels.push(driver.kernel(shader, slots, kernels.length()))
  }
  let n = config.params
  let seed = config.batch + n
  let moments = seed + 1 + graph.capacities.length()
  let rate = moments + n * config.rule.moments()
  let parts = rate + 1
  let control = parts + 1
  let next = control + 1
  let mut chunks = 0
  for i in 0..<n {
    let size = product(self.plan.nodes[config.batch + i].shape)
    if size > 0 {
      append(gradient_norm_shader(size, chunks), [
        graph.outputs[i + 1],
        seed,
        parts,
      ])
      guard norm_chunks(size) <= @int.MAX_VALUE / 2 - chunks else {
        raise ShapeError("gradient reduction workspace is too large")
      }
      chunks += norm_chunks(size)
    }
  }
  append(config.rule.control_shader(chunks, config.interval, config.limit), [
    parts,
    graph.outputs[0],
    seed,
    rate,
    control,
  ])
  for i in 0..<n {
    let index = config.batch + i
    let size = product(self.plan.nodes[index].shape)
    if size > 0 {
      let args = [index, graph.outputs[i + 1], seed, control, next + i]
      for j in 0..<config.rule.moments() {
        args.push(moments + j * n + i)
        args.push(next + (j + 1) * n + i)
      }
      args.push(rate)
      append(config.rule.update_shader(size, config.decay), args)
    }
  }
  let executable = {
    kernels: FixedArray::from_array(kernels),
    capacities: graph.capacities,
    chunks,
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
fn TrainingPlan::submit(
  self : TrainingPlan,
  driver : MetalDriver,
  batch : Array[MetalTensor],
  current : TrainingBuffers,
  n : Int32,
  rate : MetalTensor,
) -> (MetalHandle, TrainingBuffers) raise TensorError {
  let slots = batch.map(x => x.data)
  for x in current.values[:n] {
    slots.push(x.data)
  }
  slots.push(current.control)
  for size in self.capacities {
    slots.push(driver.buffer(size))
  }
  for m in current.values[n:] {
    slots.push(m.data)
  }
  slots.push(rate.data)
  slots.push(driver.buffer(self.chunks * 2))
  let control = driver.buffer(CONTROL_WORDS)
  slots.push(control)
  let values = current.values.map(x => {
    let data = driver.buffer(product(x.shape))
    slots.push(data)
    { ..x, data, }
  })
  let cmd = driver.dispatch(self.kernels, FixedArray::from_array(slots))
  (cmd, { values, control, })
}
