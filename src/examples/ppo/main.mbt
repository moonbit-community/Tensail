///|
priv struct Sample {
  observation : Array[Double]
  action : Int32
  logp : Double
  value : Double
  // None continues the trajectory. A boundary supplies the bootstrap value,
  // zero for a true terminal, the final observation's value for a time limit.
  boundary : Double?
}

///|
fn Agent::collect(
  self : Agent,
  initial : State,
  count : Int32,
  rng : @random.Rand,
) -> (Array[Sample], State) raise TensorError {
  let mut state = initial
  let samples = []
  for i in 0..<count {
    let observation = state.observe()
    let (policy, v) = self.forward(@ts.tensor(observation, [1, 4]), Eval)
    let action = policy.sample(rng~).at([0])
    let next = state.advance(action)
    let failed = next.failed()
    let truncated = next.elapsed == HORIZON
    let boundary = if failed {
      Some(0.0)
    } else if truncated || i == count - 1 {
      let (_, bootstrap) = self.forward(
        @ts.tensor(next.observe(), [1, 4]),
        Eval,
      )
      Some(bootstrap.item())
    } else {
      None
    }
    samples.push({
      observation,
      action,
      logp: policy.log_probs.at([0, action]),
      value: v.item(),
      boundary,
    })
    state = if failed || truncated { reset(rng) } else { next }
  }
  (samples, state)
}

///|
/// The environment scores one per step, including the terminal transition.
/// Train the value head in tenths of a point to balance its gradients against
/// the normalized policy objective. Evaluation reports unscaled returns.
fn advantages(samples : Array[Sample]) -> Array[Double] {
  let gamma = 0.99
  let lambda = 0.95
  let result = Array::make(samples.length(), 0.0)
  let mut carry = 0.0
  let mut next = 0.0
  for i = samples.length() - 1; i >= 0; i = i - 1 {
    let sample = samples[i]
    if sample.boundary is Some(v) {
      next = v
      carry = 0.0
    }
    let residual = 0.1 + gamma * next - sample.value
    carry = residual + gamma * lambda * carry
    result[i] = carry
    next = sample.value
  }
  result
}

///|
fn minibatch(
  samples : Array[Sample],
  gae : Array[Double],
  order : ArrayView[Int32],
) -> Batch raise TensorError {
  let n = order.length()
  let observations = @ts.generate([n, 4], i => {
    samples[order[i / 4]].observation[i % 4]
  })
  let actions = @ts.indices(Array::makei(n, i => samples[order[i]].action), [n])
  let old_logp = @ts.generate([n, 1], i => samples[order[i]].logp)
  let adv = @ts.generate([n, 1], i => gae[order[i]])
  let returns = @ts.generate([n, 1], i => {
    gae[order[i]] + samples[order[i]].value
  })
  {
    observations,
    actions,
    old_logp,
    advantages: adv.layer_norm([n, 1], eps=1.0e-8),
    returns,
  }
}

///|
const WIDTH = 64

///|
const EVALUATION_SEED = 1979UL

///|
fn train(seed : UInt64) -> @nn.Sequential raise TensorError {
  let rng = @ts.generator(seed)
  let net = agent(4, WIDTH, 2, rng)
  let actor = @nn.Sequential([net.encoder, net.policy])
  let mut state = reset(rng)
  let rollout = 1024
  let batch_size = 64
  let rounds = 48
  let baseline = evaluate(actor, 100, seed=EVALUATION_SEED)
  println("Seed \{seed}, initial return \{evaluate(actor, 10)}")
  for round in 0..<rounds {
    let (samples, last) = net.collect(state, rollout, rng)
    state = last
    let gae = advantages(samples)
    net.optimizer.set_learning_rate(
      0.00075 * (1.0 - round.to_double() / rounds.to_double()),
    )
    for _ in 0..<4 {
      let order = rng.permutation(length=rollout)
      for i = 0; i < rollout; i = i + batch_size {
        ignore(net.update(minibatch(samples, gae, order[i:i + batch_size])))
      }
    }
    if (round + 1) % 8 == 0 {
      let score = evaluate(actor, 10)
      println("\{(round+1)*rollout} steps, mean return \{score}")
    }
  }
  let final_score = evaluate(actor, 100, seed=EVALUATION_SEED)
  println(
    "100 independent evaluation starts, mean return \{baseline} -> \{final_score}",
  )
  actor
}

///|
let seeds : ReadOnlyArray[UInt64] = [7UL, 23UL, 257UL]

///|
#cfg(not(target="native"))
fn main {
  for seed in seeds {
    ignore(try! train(seed))
  }
}

///|
/// Emit the actor in torch.nn.Sequential key order. No file is created unless
/// an existing output directory is supplied. Existing weights are preserved.
#cfg(target="native")
async fn main {
  let destination = match @env.args() {
    [_] => None
    [_, "--eval", path] => {
      let actor = decode_actor(@fs.read_binary(path))
      let score = evaluate(actor, 100, seed=EVALUATION_SEED)
      println("100 independent evaluation starts, mean return \{score}")
      return
    }
    [_, "--export-dir", dir] => Some(dir)
    _ => {
      println("Usage: ppo [--export-dir DIRECTORY | --eval FILE]")
      @env.exit(2)
    }
  }
  for seed in seeds {
    let actor = train(seed)
    if destination is Some(dir) {
      let bytes = encode_actor(actor)
      @fs.write_binary(
        "\{dir}/actor-\{seed}.safetensors",
        bytes,
        create_mode=CreateNew,
      )
    }
  }
}
