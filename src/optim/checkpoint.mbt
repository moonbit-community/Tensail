///|
const FORMAT = "tensail.optimizer.v1"

///|
/// Save parameters in optimizer order together with all moments and current
/// hyperparameters. This does not include application data or random streams.
pub fn Optimizer::checkpoint(
  self : Optimizer,
) -> Bytes raise @safetensors.FormatError {
  let data : Map[String, Tensor] = Map([])
  for i, p in self.params {
    data["param.\{i}"] = p.value(mode=Eval)
  }
  let meta : Map[String, String] = {
    "format": FORMAT,
    "step": self.count.to_string(),
    "lr": self.lr.to_string(),
    "weight_decay": self.decay.to_string(),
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
    guard p.shape() == x.shape() && p.dtype() == x.dtype() else {
      raise @tensail.InvalidArgument("incompatible checkpoint tensor \{key}")
    }
    guard x.all_finite() else {
      raise @tensail.InvalidArgument("nonfinite checkpoint tensor \{key}")
    }
    x
  })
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
  let step = @string.parse_int(meta.get_or_default("step", "")) catch {
    _ => raise @tensail.InvalidArgument("invalid step count")
  }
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
  guard tensors.is_empty() else {
    raise @tensail.InvalidArgument("unexpected checkpoint tensors")
  }
  for i, p in params {
    p.assign(weights[i])
  }
  opt.count = step
  opt
}
