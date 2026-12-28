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
  mps_aligned : (Int32, Int32, Int32) -> Bool
  matmul : (Int32, Int32, Int32, Int32, Int32, Int32, Int32, Bool, Bool) -> MetalHandle
  compact : Bool
  simd_matrix : Bool
  upload16 : (FixedArray[UInt16], Int32, Int32) -> MetalHandle
  download16 : (MetalHandle, FixedArray[UInt16]) -> Bool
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
/// Immutable dense Float32, Float16 or BFloat16 storage on the selected Metal device.
struct MetalTensor {
  data : MetalHandle
  dtype : DType
  shape : Array[Int32]
}

///|
/// Upload logical tensor contents. Detach tracked tensors explicitly to
/// keep a transfer from silently severing the eager gradient graph.
pub fn Tensor::to_metal(self : Tensor) -> MetalTensor raise TensorError {
  capture_forbidden("device transfer during capture")
  guard self.dtype() != F64 else {
    raise DTypeError("Metal does not support Float64")
  }
  guard !self.requires_grad() else {
    raise GradientError("detach a tracked tensor before uploading it to Metal")
  }
  let driver = require_metal()
  let x = self.contiguous()
  let data = match x.buf {
    Singles(values) => (driver.upload)(values, x.layout.offset, x.numel())
    Compact(_, values) if driver.compact =>
      (driver.upload16)(values, x.layout.offset, x.numel())
    Compact(_) => raise DeviceError("Metal plugin lacks compact transfers")
    Doubles(_) => raise DTypeError("Metal does not support Float64")
  }
  guard (driver.valid)(data) else { raise DeviceError("Metal upload failed") }
  { data, dtype: x.dtype(), shape: x.layout.shape, }
}

///|
/// Physical storage format of this device allocation.
pub fn MetalTensor::dtype(self : MetalTensor) -> DType {
  self.dtype
}

///|
/// Whether the loaded plugin supports direct 16-bit transfers.
pub fn metal_compact_available() -> Bool {
  metal_driver is Some(driver) && driver.compact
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
  if self.dtype is (F16 | BF16) {
    let out = FixedArray::make(product(self.shape), (0 : UInt16))
    guard (driver.download16)(self.data, out) else {
      raise DeviceError("Metal download failed")
    }
    return dense(Compact(packed_format(self.dtype), out), self.shape)
  }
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
  requested : Array[Int32]
  formats : Array[DType]
  summary : MetalSummary
  capacities : Array[Int32]
  outputs : Array[Int32]
}

///|
/// Required physical input formats in positional order.
pub fn MetalPlan::input_dtypes(self : MetalPlan) -> Array[DType] {
  self.formats.copy()
}

///|
/// Compiled cost after eliding conversions for compact inputs.
pub fn MetalPlan::summary(self : MetalPlan) -> MetalSummary {
  self.summary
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
fn MetalDriver::buffer(
  self : MetalDriver,
  size : Int32,
) -> MetalHandle raise TensorError {
  let buffer = (self.allocate)(size)
  guard (self.valid)(buffer) else {
    raise DeviceError("Metal buffer allocation failed")
  }
  buffer
}

///|
fn MetalDriver::kernel(
  self : MetalDriver,
  shader : Shader,
  slots : Array[Int32],
  index : Int32,
) -> MetalHandle raise TensorError {
  let error = FixedArray::make(2048, b'\x00')
  let op = (self.compute)(
    @utf8.encode(shader.source),
    FixedArray::from_array(slots),
    shader.groups,
    shader.threads,
    error,
  )
  guard (self.valid)(op) else {
    raise device_failure(
      "Metal kernel compilation failed at step \{index}",
      error,
    )
  }
  op
}

///|
fn MetalDriver::dispatch(
  self : MetalDriver,
  kernels : FixedArray[MetalHandle],
  buffers : FixedArray[MetalHandle],
) -> MetalHandle raise TensorError {
  let cmd = (self.submit)(kernels, buffers)
  guard (self.valid)(cmd) else {
    raise DeviceError("Metal command submission failed")
  }
  cmd
}

///|
fn MetalDriver::finish(
  self : MetalDriver,
  cmd : MetalHandle,
) -> Unit raise TensorError {
  let error = FixedArray::make(1024, b'\x00')
  guard (self.wait)(cmd, error) else {
    raise device_failure("Metal command failed", error)
  }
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
    guard x.dtype == self.formats[i] else {
      raise DTypeError("Metal input \{i} has the wrong storage precision")
    }
  }
  let count = inputs.length()
  let buffers = FixedArray::makei(count + self.capacities.length(), i => {
    if i < count {
      return inputs[i].data
    }
    driver.buffer(self.capacities[i - count])
  })
  let results : Array[MetalTensor] = Array::makei(self.outputs.length(), i => {
    data: buffers[self.outputs[i]],
    dtype: F32,
    shape: self.plan.nodes[self.plan.outputs[i]].shape,
  })
  if self.kernels.length() == 0 {
    return { command: None, results, }
  }
  let cmd = driver.dispatch(self.kernels, buffers)
  { command: Some(cmd), results, }
}

///|
/// Wait for this specific command and check completion before exposing data.
/// Repeated waits return independent arrays of the same immutable tensors.
pub fn MetalJob::wait(self : MetalJob) -> Array[MetalTensor] raise TensorError {
  if self.command is Some(cmd) {
    require_metal().finish(cmd)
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
/// Compile shape-specialized pipelines. Supply compact input indices to
/// request 16-bit uploads for eligible autocast operands. Inspect input_dtypes
/// before binding tensors. Shared Float32 uses take precedence.
/// Pass fuse=false to measure the same operations with explicit intermediates.
pub fn Plan::metal(
  self : Plan,
  fuse~ : Bool = true,
  compact~ : ArrayView[Int32] = [],
) -> MetalPlan raise TensorError {
  let driver = require_metal()
  let self = self.lower_products(None)
  let formats = self.input_formats(compact, driver.compact)
  let schedule = self.schedule(fuse, formats~)
  let kernels = []
  fn append_shader(
    shader : Shader,
    slots : Array[Int32],
  ) -> Unit raise TensorError {
    kernels.push(driver.kernel(shader, slots, kernels.length()))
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
      Input | Reshape(_) | Detach | Contiguous | Affine(_) =>
        abort("non-executable step in Metal schedule")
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
      Sum(axes~, mean~, ..) => step.sum_shader(self, size, axes, mean)
      Softmax(kind) => step.softmax_shader(self, size, kind, overwrite?)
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
        let a = self.operand_type(step.args[0])
        let b = self.operand_type(step.args[1])
        // Float32 output alone does not guarantee Float32 accumulation
        // with half inputs to MPS. Keep mixed products in our own kernels.
        if a == F32 &&
          b == F32 &&
          step.mps_shape(self, dims) is Some((rows, count)) &&
          (driver.mps_aligned)(rows, dims.n, dims.k) {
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
          )
          guard (driver.valid)(op) else {
            raise DeviceError("MPS matrix pipeline creation failed")
          }
          kernels.push(op)
          continue
        }
        if driver.simd_matrix &&
          a == b &&
          dims.m >= 32 &&
          dims.n >= 32 &&
          dims.k > 0 {
          step.simd_product(self, dims, a)
        } else {
          step.batch_shader(self, dims, size)
        }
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
    requested: compact.to_owned(),
    formats,
    summary: schedule.summary,
    kernels: FixedArray::from_array(kernels),
    capacities: schedule.capacities,
    outputs: self.outputs.map(id => schedule.slots[id]),
  }
}
