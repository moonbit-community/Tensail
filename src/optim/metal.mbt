///|
/// The final batch's objective before the update. A scaled gradient
/// overflow has no update, and the next batch uses the reduced scale.
pub struct MetalStep {
  loss : Double
  update : StepStats?
}

///|
/// Owns the current device weights, moments and scaler. The source optimizer
/// and module are host snapshots until sync. A host learning rate change
/// takes effect at the next run without invalidating compiled programs.
struct MetalTrainer {
  host : Optimizer
  device : @tensail.MetalTraining
  mut leaves : Array[Tensor]
  mut published_scale : Scaling?
  mut published_key : @tensail.RandomKey?
  mut steps : Int32
  mut scaling : Scaling?
  mut running : Bool
}

///|
fn check_device_scalar(x : Double) -> Unit raise TensorError {
  // Subnormals can silently become zero in Apple GPU arithmetic.
  let value = Float::from_double(x)
  guard value.is_finite() && (x == 0 || value.abs() >= @float.min_positive) else {
    raise @tensail.InvalidArgument(
      "Metal optimizer coefficients must be zero or normal Float32 values",
    )
  }
}

///|
/// Capture a pure scalar objective over data inputs and this optimizer's
/// Float32 parameters. Read parameters through their current training leaves
/// inside the closure, for example model.forward(xs[0], Train). Keep model
/// structure and captured constants fixed. Autocast also covers backward
/// products. Enable loss scaling on the optimizer before creating the session.
pub fn Optimizer::metal(
  self : Optimizer,
  spec : ArrayView[Array[@tensail.Dim]],
  loss : (Array[Tensor]) -> Tensor raise TensorError,
  autocast? : @tensail.DType,
  key? : @tensail.RandomKey,
  max_norm? : Double,
  capacity~ : Int32 = 8,
) -> MetalTrainer raise TensorError {
  self.metal_indexed(
    spec,
    [],
    (xs, _) => loss(xs),
    autocast?,
    key?,
    max_norm?,
    capacity~,
  )
}

///|
/// Train with resident integer inputs, for example token IDs and class
/// labels. The callback receives floating data first and index grids second.
pub fn Optimizer::metal_indexed(
  self : Optimizer,
  spec : ArrayView[Array[@tensail.Dim]],
  index_spec : ArrayView[Array[@tensail.Dim]],
  loss : (Array[Tensor], Array[@tensail.Indices]) -> Tensor raise TensorError,
  autocast? : @tensail.DType,
  key? : @tensail.RandomKey,
  max_norm? : Double,
  capacity~ : Int32 = 8,
) -> MetalTrainer raise TensorError {
  check_limit(max_norm)
  if max_norm is Some(limit) {
    check_device_scalar(limit)
  }
  check_device_scalar(self.lr)
  check_device_scalar(self.decay)
  let (rule, slots) : (@tensail.MetalRule, Array[Tensor]) = match self.rule {
    Sgd(momentum~, nesterov~, velocity~) => {
      check_device_scalar(momentum)
      (Momentum(momentum~, nesterov~), velocity)
    }
    Adam(beta1~, beta2~, eps~, decoupled~, first~, second~) => {
      check_device_scalar(beta1)
      check_device_scalar(beta2)
      check_device_scalar(eps)
      (Adaptive(beta1~, beta2~, eps~, decoupled~), first + second)
    }
  }
  let (scale, good, interval) = match self.scaling {
    None => (1.0, 0, 0)
    Some(s) => {
      check_device_scalar(s.value)
      (s.value, s.good, s.interval)
    }
  }
  let leaves = () => self.params.map(p => p.value())
  let key = if key is Some(_) { key } else { self.random_key }
  let device = @tensail.metal_training(
    spec,
    index_spec,
    loss,
    leaves,
    slots,
    rule,
    lr=self.lr,
    decay=self.decay,
    step=self.count,
    scale~,
    good~,
    interval~,
    limit?=max_norm,
    autocast?,
    key?,
    capacity~,
  )
  {
    host: self,
    device,
    leaves: leaves(),
    published_scale: self.scaling,
    published_key: self.random_key,
    steps: self.count,
    scaling: self.scaling,
    running: false,
  }
}

///|
fn MetalTrainer::check_owner(self : MetalTrainer) -> Unit raise TensorError {
  guard !self.running else {
    raise @tensail.InvalidArgument("recursive Metal training")
  }
  guard self.published_key == self.host.random_key else {
    raise @tensail.GradientError(
      "host random key changed during Metal training",
    )
  }
  guard self.published_scale == self.host.scaling else {
    raise @tensail.GradientError(
      "host loss scaler changed during Metal training",
    )
  }
  for i, p in self.host.params {
    guard physical_equal(p.value(), self.leaves[i]) else {
      raise @tensail.GradientError(
        "host parameter changed during Metal training",
      )
    }
  }
}

///|
/// Submit one step per batch, in order. The device propagates optimizer
/// state between steps. The final report is the only data read back. A
/// hard error rejects the entire run, including earlier candidates.
/// A scaled overflow skips just the affected batch.
pub fn MetalTrainer::run(
  self : MetalTrainer,
  batches : ArrayView[Array[@tensail.MetalTensor]],
  indices~ : ArrayView[Array[@tensail.MetalIndices]] = [],
) -> MetalStep raise TensorError {
  self.check_owner()
  check_device_scalar(self.host.lr)
  self.running = true
  defer {
    self.running = false
  }
  let r = self.device.run(batches, indices~, lr=self.host.lr)
  self.steps = r.step
  if self.scaling is Some(s) {
    self.scaling = Some({ ..s, good: r.good, value: r.scale, })
  }
  let update = if r.norm.is_finite() {
    Some({ step: r.step, grad_norm: r.norm, clip_scale: r.clip, })
  } else {
    None
  }
  { loss: r.loss, update, }
}

///|
/// Perform one forward, backward, clipping and optimizer step. Inputs
/// stay on the GPU and are safe to reuse on later calls.
pub fn MetalTrainer::step(
  self : MetalTrainer,
  batch : ArrayView[@tensail.MetalTensor],
  indices~ : ArrayView[@tensail.MetalIndices] = [],
) -> MetalStep raise TensorError {
  self.run([batch.to_owned()], indices=[indices.to_owned()])
}

///|
/// Number of accepted updates, including those before the session.
pub fn MetalTrainer::step_count(self : MetalTrainer) -> Int32 {
  self.steps
}

///|
/// The key for the next stochastic batch. A failed run leaves it unchanged.
pub fn MetalTrainer::random_key(self : MetalTrainer) -> @tensail.RandomKey? {
  self.device.random_key()
}

///|
/// Scale for the next VJP, or None when scaling is disabled.
pub fn MetalTrainer::loss_scale(self : MetalTrainer) -> Double? {
  self.scaling.map(s => s.value)
}

///|
/// Shape cache counters for the joint training program.
pub fn MetalTrainer::stats(self : MetalTrainer) -> @tensail.CacheStats {
  self.device.stats()
}

///|
/// Immutable resident weights in optimizer order, for instance to run
/// evaluation on another Metal plan without synchronizing the host model.
pub fn MetalTrainer::parameters(
  self : MetalTrainer,
) -> Array[@tensail.MetalTensor] {
  self.device.values()[:self.leaves.length()].to_owned()
}

///|
/// Publish the current weights, moments, scaler and step to the host in one
/// transaction. Call before host evaluation, checkpointing or CPU training.
/// An external parameter assignment or host step invalidates the session.
pub fn MetalTrainer::sync(self : MetalTrainer) -> Unit raise TensorError {
  self.check_owner()
  let host = self.host
  if host.count != self.steps {
    let n = self.leaves.length()
    let tensors = self.device.values().map(value => value.download())
    let rule = match host.rule {
      Sgd(momentum~, nesterov~, ..) =>
        Sgd(momentum~, nesterov~, velocity=tensors[n:].to_owned())
      Adam(beta1~, beta2~, eps~, decoupled~, ..) =>
        Adam(
          beta1~,
          beta2~,
          eps~,
          decoupled~,
          first=tensors[n:2 * n].to_owned(),
          second=tensors[2 * n:].to_owned(),
        )
    }
    host.publish(tensors[:n].to_owned())
    host.rule = rule
    host.count = self.steps
    self.leaves = host.params.map(p => p.value())
  }
  host.scaling = self.scaling
  host.random_key = self.random_key()
  self.published_key = host.random_key
  self.published_scale = self.scaling
}
