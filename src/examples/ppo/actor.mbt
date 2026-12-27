///|
/// Names follow the three Linear layers in PyTorch Sequential order.
#cfg(target="native")
let actor_keys : ReadOnlyArray[String] = [
  "0.weight", "0.bias", "2.weight", "2.bias", "4.weight", "4.bias",
]

///|
#cfg(target="native")
fn encode_actor(actor : @nn.Sequential) -> Bytes raise {
  let weights = Map([])
  for i, p in actor.parameters() {
    weights[actor_keys[i]] = p.value(mode=Eval)
  }
  @safetensors.encode(weights, metadata={ "format": "pt" })
}

///|
/// Construct a private inference network. A partial or incompatible file
/// cannot leave a caller with a partially loaded model.
#cfg(target="native")
fn decode_actor(bytes : Bytes) -> @nn.Sequential raise {
  let weights = @safetensors.decode(bytes).tensors
  guard weights.length() == actor_keys.length() else {
    raise @ts.InvalidArgument("expected six CartPole policy tensors")
  }
  let (encoder, head) = actor_layers(4, WIDTH, 2, @ts.generator(0UL))
  let actor = @nn.Sequential([encoder, head])
  for i, p in actor.parameters() {
    let key = actor_keys[i]
    guard weights.get(key) is Some(value) && value.all_finite() else {
      raise @ts.InvalidArgument("missing or nonfinite actor parameter \{key}")
    }
    p.assign(value)
  }
  actor
}
