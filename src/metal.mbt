///|
/// The native runtime finalizes each retained plugin object exactly once.
priv type MetalHandle

///|
/// The graph extension is optional as a whole. No object can be constructed
/// unless the CPU loader has resolved all of its methods.
/// Only native builds construct the table.
#warnings("-struct_never_constructed")
priv struct MetalDriver {
  valid : (MetalHandle) -> Bool
  upload : (FixedArray[Float], Int32, Int32) -> MetalHandle
  allocate : (Int32) -> MetalHandle
  download : (MetalHandle, FixedArray[Float]) -> Bool
  compute : (Bytes, FixedArray[Int32], Int32, Int32, FixedArray[Byte]) -> MetalHandle
  matmul : (Int32, Int32, Int32, Int32, Int32, Int32, Int32, Bool, Bool, Bool) -> MetalHandle
  f16_matmul : Bool
  submit : (FixedArray[MetalHandle], FixedArray[MetalHandle]) -> MetalHandle
  wait : (MetalHandle, FixedArray[Byte]) -> Bool
  metrics : (FixedArray[Int64]) -> Unit
  trim : () -> Unit
}

///|
fn require_metal() -> MetalDriver raise TensorError {
  guard metal_driver is Some(driver) else {
    raise DeviceError(
      "Metal graph execution requires the Tensail graph plugin and a compatible device",
    )
  }
  driver
}

///|
/// Monotonic process counters, except for cached_bytes. The idle pool is
/// shared with eager Metal GEMM. Transfers and commands count graph work only.
#derive(Debug, Eq)
pub struct MetalMetrics {
  allocations : Int64
  reuses : Int64
  cached_bytes : Int64
  uploaded_bytes : Int64
  downloaded_bytes : Int64
  submissions : Int64
  completed : Int64
  failed : Int64
  steps : Int64
}

///|
/// None on targets without a loaded graph backend, including GEMM-only plugins.
pub fn metal_metrics() -> MetalMetrics? {
  guard metal_driver is Some(driver) else { return None }
  let data = FixedArray::make(9, 0L)
  (driver.metrics)(data)
  Some({
    allocations: data[0],
    reuses: data[1],
    cached_bytes: data[2],
    uploaded_bytes: data[3],
    downloaded_bytes: data[4],
    submissions: data[5],
    completed: data[6],
    failed: data[7],
    steps: data[8],
  })
}

///|
/// Drop idle buffers. In-flight commands and returned tensors are unaffected.
pub fn trim_metal_cache() -> Unit {
  if metal_driver is Some(driver) {
    (driver.trim)()
  }
}

///|
/// Immutable dense Float32 storage on the selected Metal device.
struct MetalTensor {
  data : MetalHandle
  shape : Array[Int32]
}

///|
/// Upload logical tensor contents. Detach tracked tensors explicitly to
/// keep a transfer from silently severing the eager gradient graph.
pub fn Tensor::to_metal(self : Tensor) -> MetalTensor raise TensorError {
  capture_forbidden("device transfer during capture")
  guard self.dtype() == F32 else {
    raise DTypeError("Metal graphs require Float32 inputs")
  }
  guard !self.requires_grad() else {
    raise GradientError("detach a tracked tensor before uploading it to Metal")
  }
  let driver = require_metal()
  let x = self.contiguous()
  guard x.buf is Singles(values) else { raise DTypeError("expected Float32") }
  let data = (driver.upload)(values, x.layout.offset, x.numel())
  guard (driver.valid)(data) else { raise DeviceError("Metal upload failed") }
  { data, shape: x.layout.shape, }
}

///|
/// Dimensions without downloading any data.
pub fn MetalTensor::shape(self : MetalTensor) -> Array[Int32] {
  self.shape.copy()
}

///|
/// Copy a completed result to a new, detached MoonBit tensor.
pub fn MetalTensor::download(self : MetalTensor) -> Tensor raise TensorError {
  let driver = require_metal()
  let out = raw_floats(product(self.shape))
  guard (driver.download)(self.data, out) else {
    raise DeviceError("Metal download failed")
  }
  dense(Singles(out), self.shape)
}

///|
/// Compiled pipeline states and slot assignments. Replay never mutates them.
struct MetalPlan {
  plan : Plan
  kernels : FixedArray[MetalHandle]
  capacities : Array[Int32]
  outputs : Array[Int32]
}

///|
/// A submitted batch of GPU work. Results become accessible after wait.
struct MetalJob {
  command : MetalHandle?
  results : Array[MetalTensor]
}

///|
fn device_failure(context : String, error : FixedArray[Byte]) -> TensorError {
  let mut n = 0
  while n < error.length() && error[n] != 0 {
    n += 1
  }
  if n == 0 {
    return DeviceError(context)
  }
  let message = @utf8.decode_lossy(Bytes::makei(n, i => error[i]))
  DeviceError("\{context} (\{message})")
}

///|
/// Encode all steps in one command buffer. Multiple jobs may be in flight.
/// A job retains its device outputs, never a pointer to borrowed host storage.
pub fn MetalPlan::submit(
  self : MetalPlan,
  inputs : ArrayView[MetalTensor],
) -> MetalJob raise TensorError {
  let driver = require_metal()
  self.plan.check_count(inputs.length())
  for i, x in inputs {
    self.plan.check_input(i, x.shape)
  }
  let count = inputs.length()
  let buffers = FixedArray::makei(count + self.capacities.length(), i => {
    if i < count {
      return inputs[i].data
    }
    let buffer = (driver.allocate)(self.capacities[i - count])
    guard (driver.valid)(buffer) else {
      raise DeviceError("Metal buffer allocation failed")
    }
    buffer
  })
  let results : Array[MetalTensor] = Array::makei(self.outputs.length(), i => {
    data: buffers[self.outputs[i]],
    shape: self.plan.nodes[self.plan.outputs[i]].shape,
  })
  if self.kernels.length() == 0 {
    return { command: None, results, }
  }
  let cmd = (driver.submit)(self.kernels, buffers)
  guard (driver.valid)(cmd) else {
    raise DeviceError("Metal command submission failed")
  }
  { command: Some(cmd), results, }
}

///|
/// Wait for this specific command and check completion before exposing data.
/// Repeated waits return independent arrays of the same immutable tensors.
pub fn MetalJob::wait(self : MetalJob) -> Array[MetalTensor] raise TensorError {
  if self.command is Some(cmd) {
    let driver = require_metal()
    let error = FixedArray::make(1024, b'\x00')
    guard (driver.wait)(cmd, error) else {
      raise device_failure("Metal command failed", error)
    }
  }
  self.results.copy()
}

///|
/// Submit and wait once. Results stay on the device for subsequent plans.
pub fn MetalPlan::run(
  self : MetalPlan,
  inputs : ArrayView[MetalTensor],
) -> Array[MetalTensor] raise TensorError {
  self.submit(inputs).wait()
}

///|
/// Compile Float32 pipelines once, including shape-specialized broadcasts.
/// Pass fuse=false to measure the same operations with explicit intermediates.
pub fn Plan::metal(
  self : Plan,
  fuse~ : Bool = true,
) -> MetalPlan raise TensorError {
  let driver = require_metal()
  let schedule = self.schedule(fuse)
  let kernels = []
  fn append_shader(
    shader : Shader,
    slots : Array[Int32],
  ) -> Unit raise TensorError {
    let error = FixedArray::make(2048, b'\x00')
    let op = (driver.compute)(
      @utf8.encode(shader.source),
      FixedArray::from_array(slots),
      shader.groups,
      shader.threads,
      error,
    )
    guard (driver.valid)(op) else {
      raise device_failure(
        "Metal kernel compilation failed at step \{kernels.length()}",
        error,
      )
    }
    kernels.push(op)
  }
  for step in schedule.steps {
    let node = self.nodes[step.root]
    let size = product(node.shape)
    if size == 0 {
      continue
    }
    let slots = step.args.map(id => schedule.slots[id])
    let dest = schedule.slots[step.result]
    let overwrite = slots.search(dest)
    let shader = match node.op {
      Input | Reshape | Detach => abort("non-executable step in Metal schedule")
      Fill(_) | Expand | Map(_) | Zip(_) =>
        step.map_shader(self, size, overwrite?)
      Pack(kind) => kind.pack_shader(size)
      Permute(order) => {
        let input = Layout::dense(self.nodes[node.args[0]].shape)
        view_shader(
          size,
          Layout::view(node.shape, order.map(i => input.strides[i]), 0),
        )
      }
      Slice(slice) =>
        view_shader(
          size,
          slice.layout(Layout::dense(self.nodes[node.args[0]].shape)),
        )
      ScatterSlice(slice) => step.scatter_shader(node.shape, slice)
      Sum(axis~, mean~, ..) => step.sum_shader(self, size, axis, mean)
      Softmax(log~) => step.softmax_shader(self, size, log, overwrite?)
      NormGrad(suffix~, eps~, center~) =>
        step.norm_shader(
          self,
          size,
          product(suffix),
          eps,
          center,
          backward=true,
        )
      Normalize(suffix~, eps~, center~) =>
        step.norm_shader(self, size, product(suffix), eps, center)
      Matmul(dims) => {
        if step.root != step.result {
          append_shader(step.attention_shader(self, dims), slots + [dest])
          continue
        }
        let a = self.nodes[step.args[0]].op.operand_type()
        let b = self.nodes[step.args[1]].op.operand_type()
        let mps = a == b && (a == F32 || (a == F16 && driver.f16_matmul))
        if mps && step.mps_shape(self, dims) is Some((rows, count)) {
          let op = (driver.matmul)(
            slots[0],
            slots[1],
            dest,
            rows,
            dims.n,
            dims.k,
            count,
            dims.ta,
            dims.tb,
            a == F16,
          )
          guard (driver.valid)(op) else {
            raise DeviceError("MPS matrix pipeline creation failed")
          }
          kernels.push(op)
          continue
        }
        step.batch_shader(self, dims, size)
      }
    }
    if step.partitions > 1 {
      slots.push(schedule.partial_slot)
      append_shader(shader, slots)
      append_shader(step.merge_shader(self, size), [schedule.partial_slot, dest])
    } else {
      if overwrite is None {
        slots.push(dest)
      }
      append_shader(shader, slots)
    }
  }
  {
    plan: self,
    kernels: FixedArray::from_array(kernels),
    capacities: schedule.capacities,
    outputs: self.outputs.map(id => schedule.slots[id]),
  }
}
