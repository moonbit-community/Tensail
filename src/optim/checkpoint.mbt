///|
const FORMAT = "tensail.optimizer.v1"

///|
/// Save parameters in optimizer order together with all moments and current
/// hyperparameters and a synchronized Metal random key, if present.
/// Application data and eager PCG streams remain caller-owned.
pub fn Optimizer::checkpoint(
  self : Optimizer,
) -> Bytes raise @safetensors.FormatError {
  let data : Map[String, Tensor] = Map([])
  for i, p in self.params {
    let model = p.value(mode=Eval)
    data["param.\{i}"] = model
    if model.dtype() != compute_dtype(model.dtype()) {
      data["master.\{i}"] = self.weight(i)
    }
  }
  let meta : Map[String, String] = {
    "format": FORMAT,
    "step": self.count.to_string(),
    "lr": self.lr.to_string(),
    "weight_decay": self.decay.to_string(),
  }
  if self.scaling is Some(s) {
    meta["loss_scale"] = s.value.to_string()
    meta["growth_interval"] = s.interval.to_string()
    meta["growth_tracker"] = s.good.to_string()
  }
  if self.random_key is Some(k) {
    meta["philox_seed"] = k.seed.to_string()
    meta["philox_counter"] = k.counter.to_string()
  }
  match self.rule {
    Sgd(momentum~, nesterov~, velocity~) => {
      meta["rule"] = "sgd"
      meta["momentum"] = momentum.to_string()
      meta["nesterov"] = nesterov.to_string()
      for i, v in velocity {
        data["velocity.\{i}"] = v
      }
    }
    Adam(beta1~, beta2~, eps~, decoupled~, first~, second~) => {
      meta["rule"] = if decoupled { "adamw" } else { "adam" }
      meta["beta1"] = beta1.to_string()
      meta["beta2"] = beta2.to_string()
      meta["eps"] = eps.to_string()
      for i, m in first {
        data["first.\{i}"] = m
        data["second.\{i}"] = second[i]
      }
    }
  }
  @safetensors.encode(data, metadata=meta)
}

///|
fn number(meta : Map[String, String], key : String) -> Double raise TensorError {
  @string.parse_double(meta.get_or_default(key, "")) catch {
    _ => raise @tensail.InvalidArgument("invalid checkpoint field \{key}")
  }
}

///|
fn take_slots(
  tensors : Map[String, Tensor],
  params : ArrayView[Parameter],
  prefix : String,
) -> Array[Tensor] raise TensorError {
  Array::makei(params.length(), i => {
    let key = "\{prefix}.\{i}"
    guard tensors.remove_and_get(key) is Some(x) else {
      raise @tensail.InvalidArgument("missing checkpoint tensor \{key}")
    }
    let p = params[i].value()
    let dtype = if prefix == "param" {
      p.dtype()
    } else {
      compute_dtype(p.dtype())
    }
    guard p.shape() == x.shape() && dtype == x.dtype() else {
      raise @tensail.InvalidArgument("incompatible checkpoint tensor \{key}")
    }
    guard x.all_finite() else {
      raise @tensail.InvalidArgument("nonfinite checkpoint tensor \{key}")
    }
    x
  })
}

///|
fn integer(meta : Map[String, String], key : String) -> Int32 raise TensorError {
  @string.parse_int(meta.get_or_default(key, "")) catch {
    _ => raise @tensail.InvalidArgument("invalid integer field \{key}")
  }
}

///|
/// Restore a checkpoint into distinct parameters in their original order.
/// A new optimizer is returned. On error, no existing parameter is replaced.
pub fn restore(
  params : ArrayView[Parameter],
  checkpoint : BytesView,
) -> Optimizer raise TensorError {
  let archive = @safetensors.decode(checkpoint) catch {
    _ => raise @tensail.InvalidArgument("invalid SafeTensors checkpoint")
  }
  let meta = archive.metadata
  let tensors = archive.tensors
  guard meta.get("format") == Some(FORMAT) else {
    raise @tensail.InvalidArgument("unknown checkpoint format")
  }
  let step = integer(meta, "step")
  guard step >= 0 else { raise @tensail.InvalidArgument("negative step count") }
  let lr = number(meta, "lr")
  let decay = number(meta, "weight_decay")
  let weights = take_slots(tensors, params, "param")
  let opt = match meta.get("rule") {
    Some("sgd") => {
      let momentum = number(meta, "momentum")
      let nesterov = @string.parse_bool(meta.get_or_default("nesterov", "")) catch {
        _ => raise @tensail.InvalidArgument("invalid nesterov flag")
      }
      let opt = sgd(params, lr~, momentum~, nesterov~, weight_decay=decay)
      if momentum > 0 {
        let velocity = take_slots(tensors, params, "velocity")
        opt.rule = Sgd(momentum~, nesterov~, velocity~)
      }
      opt
    }
    Some("adam" | "adamw" as kind) => {
      let beta1 = number(meta, "beta1")
      let beta2 = number(meta, "beta2")
      let eps = number(meta, "eps")
      let decoupled = kind == "adamw"
      let opt = adaptive(params, lr, beta1, beta2, eps, decay, decoupled~)
      let first = take_slots(tensors, params, "first")
      let second = take_slots(tensors, params, "second")
      for moment in second {
        if moment.numel() > 0 && moment.min().item() < 0 {
          raise @tensail.InvalidArgument("negative Adam second moment")
        }
      }
      opt.rule = Adam(beta1~, beta2~, eps~, decoupled~, first~, second~)
      opt
    }
    _ => raise @tensail.InvalidArgument("unknown optimizer in checkpoint")
  }
  if meta.contains("philox_seed") || meta.contains("philox_counter") {
    let key = @tensail.RandomKey(
      @string.parse_uint64(meta.get_or_default("philox_seed", "")),
      counter=@string.parse_uint64(meta.get_or_default("philox_counter", "")),
    ) catch {
      _ => raise @tensail.InvalidArgument("invalid Philox state")
    }
    opt.random_key = Some(key)
  }
  if meta.contains("loss_scale") ||
    meta.contains("growth_tracker") ||
    meta.contains("growth_interval") {
    let value = number(meta, "loss_scale")
    let interval = integer(meta, "growth_interval")
    let good = integer(meta, "growth_tracker")
    guard good >= 0 &&
      good < interval &&
      value.is_finite() &&
      value > 0 &&
      Float::from_double(value).to_double() == value else {
      raise @tensail.InvalidArgument("invalid loss scaling state")
    }
    opt.scaling = Some({ value, interval, good, })
  }
  // Validate the model and its full-precision counterpart as a pair
  // before replacing any live parameter.
  for i, w in weights {
    if w.dtype() != compute_dtype(w.dtype()) {
      guard tensors.remove_and_get("master.\{i}") is Some(m) &&
        m.dtype() == F32 &&
        m.shape() == w.shape() &&
        m.all_finite() &&
        m.cast(w.dtype()).eq(w).all() else {
        raise @tensail.InvalidArgument(
          "missing or inconsistent master weight \{i}",
        )
      }
      weights[i] = m
    }
  }
  guard tensors.is_empty() else {
    raise @tensail.InvalidArgument("unexpected checkpoint tensors")
  }
  opt.publish(weights)
  opt.count = step
  opt
}
