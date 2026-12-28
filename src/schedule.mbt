///|
/// Static cost of the Metal schedule. A step encodes a compute kernel or
/// a matrix operation. MPS may internally dispatch more than one kernel.
/// Scratch excludes caller inputs, returned outputs and driver allocations.
#derive(Debug, Eq)
pub struct MetalSummary {
  operations : Int32
  steps : Int32
  scratch_slots : Int32
  scratch_bytes : Int64
  intermediate_bytes : Int64
}

///|
/// Inspect fusion and temporary storage without a GPU or a driver.
pub fn Plan::metal_summary(self : Plan, fuse~ : Bool = true) -> MetalSummary {
  self.lower_products(None).schedule(fuse).summary
}

///|
/// A step has one published result. The remaining operations in body
/// compute thread-local values at a common logical index.
priv struct Step {
  result : Int32
  root : Int32
  body : Array[Int32]
  args : Array[Int32]
  partitions : Int32
}

///|
/// With binary operators a tree of n operations has at most n + 1
/// external operands. Leave room for the destination and stay well
/// below Metal's per-kernel buffer argument limit.
const MAX_STEP_OPS : Int32 = 15

///|
fn Operation::device_alias(self : Operation) -> Bool {
  self is (Reshape(_) | Detach | Contiguous)
}

///|
fn Operation::is_map(self : Operation) -> Bool {
  match self {
    Map(_) | Zip(_) | Expand | Fill(_) | Random(_) | Detach => true
    _ => false
  }
}

///|
fn Plan::groups(self : Plan, fuse : Bool, owners : Array[Int32]) -> Array[Step] {
  let absorbed = Array::make(self.nodes.length(), false)
  let steps = []
  for i = self.nodes.length() - 1; i >= self.input_count; i = i - 1 {
    if absorbed[i] || owners[i] != i {
      continue
    }
    let node = self.nodes[i]
    if fuse &&
      node.op is Matmul(dims) &&
      self.attention_step(i, dims) is Some(step) {
      for op_id in step.body {
        absorbed[op_id] = true
      }
      steps.push(step)
      continue
    }
    if node.op
      is (Matmul(_)
      | Convolve(_)
      | Patches(_)
      | Pooling(_)
      | PoolGrad(_)
      | NormGrad(_)
      | Permute(_)
      | Gather(_)
      | Scatter(_)
      | Slice(_)
      | ScatterSlice(_)) {
      steps.push({
        result: i,
        root: i,
        body: [i],
        args: node.args,
        partitions: if node.op is Convolve(spec, Filters) {
          spec.filter_partitions()
        } else {
          1
        },
      })
      continue
    }
    let domain = match node.op {
      Sum(_) | Softmax(_) => self.nodes[node.args[0]].shape
      _ => node.shape
    }
    let mut root = i
    let pending = node.args.copy()
    let body = [i]
    let args = []
    // Visit producers in reverse topological order. When one is selected,
    // every consumer in this group has already contributed its edge. A
    // missing use belongs to another step or to a requested output.
    while !pending.is_empty() {
      let mut id = pending[0]
      for arg in pending {
        id = id.max(arg)
      }
      let mut edges = 0
      for j = pending.length() - 1; j >= 0; j = j - 1 {
        if pending[j] == id {
          ignore(pending.remove(j))
          edges += 1
        }
      }
      let producer = self.nodes[id]
      let row = producer.op is Softmax(_) || producer.op is Normalize(_)
      // An indexed load can feed a reduction without materializing the
      // selected slices. The reduction still determines the output shape.
      let sink = self.nodes[root].op
      let indexed = producer.op is Gather(_) || producer.single_target()
      let indexed_sum = indexed && sink is Sum(_) && product(domain) > 0
      // Keep MPS for large Float32 products. Replacing it with a custom
      // product costs more than a separate bias/activation dispatch.
      let epilogue = indexed ||
        producer.op is Convolve(_, Features | Image) ||
        (
          producer.op is Matmul(dims) &&
          dims.k > 0 &&
          (
            dims.m < 32 ||
            dims.n < 32 ||
            self.operand_type(producer.args[0]) != F32
          ) &&
          body.any(n => self.nodes[n].op is Zip(Plus)) &&
          self.attention_step(id, dims) is None
        )
      let can_absorb = producer.op.is_map() ||
        indexed_sum ||
        (epilogue && sink is Pack(_)) ||
        ((row || epilogue) && sink.is_map())
      // A constant or scalar scale/shift used by a broadcast (for example
      // the seed of a mean gradient) costs less than a separate dispatch.
      let fits = producer.shape == domain ||
        producer.op is Fill(_) ||
        (producer.op is Map(Scalar(_)) && product(producer.shape) == 1)
      if fuse &&
        can_absorb &&
        body.length() < MAX_STEP_OPS &&
        edges == self.uses[id] &&
        fits {
        if row || epilogue {
          // Only one collective in a group. Keep other tail dependencies
          // as bindings so the load and store functions never refer to one
          // another's thread-local variables.
          if !indexed_sum {
            root = id
          }
          for arg in pending {
            if !args.contains(arg) {
              args.push(arg)
            }
          }
          pending.clear()
        }
        absorbed[id] = true
        body.push(id)
        if epilogue {
          // The first bindings belong to the specialized loader. It
          // computes a different address from the pointwise tail.
          let tail = args.copy()
          args.clear()
          args.append(producer.args)
          args.append(tail)
          break
        }
        pending.append(producer.args)
      } else if !args.contains(id) {
        args.push(id)
      }
    }
    let rows = product(node.shape)
    let partitions = if node.op is Sum(_) && rows > 0 && rows < 1024 {
      // Long, narrow reductions otherwise leave most compute units idle.
      // A second pass reads at most 1024 partial sums across all rows.
      let width = product(domain) / rows
      (width / 2048).min(1024 / rows).max(1)
    } else {
      1
    }
    steps.push({ result: i, root, body: body.rev(), args, partitions, })
  }
  steps.rev()
}

///|
priv struct Schedule {
  steps : Array[Step]
  slots : Array[Int32]
  capacities : Array[Int32]
  partial_slot : Int32
  summary : MetalSummary
}

///|
/// Slot numbers start after the external inputs. Reuse the smallest free
/// slot that fits, otherwise grow the largest free slot before allocation.
fn reserve_slot(
  free : Array[Int32],
  capacities : Array[Int32],
  size : Int32,
) -> Int32 {
  if free.is_empty() {
    capacities.push(size)
    return capacities.length() - 1
  }
  let mut best = 0
  for i, slot in free {
    let other = capacities[slot]
    let current = capacities[free[best]]
    if (current < size && other > current) || (other >= size && other < current) {
      best = i
    }
  }
  let slot = free.remove(best)
  capacities[slot] = capacities[slot].max(size)
  slot
}

///|
fn Plan::owners(self : Plan, formats? : Array[DType]) -> Array[Int32] {
  // Metadata-only aliases share a single lifetime with the original
  // owner, including chains retained as outputs.
  let owners = Array::makei(self.nodes.length(), i => i)
  for i, node in self.nodes {
    if node.op.device_alias() {
      owners[i] = owners[node.args[0]]
    } else if node.op is Pack(kind) && formats is Some(types) {
      // A prepacked input already owns the physical storage. Propagate
      // its identity to later views in this same topological pass.
      let id = owners[node.args[0]]
      if id < self.input_count && types[id] == kind.dtype() {
        owners[i] = id
      }
    }
  }
  owners
}

///|
fn Plan::schedule(
  self : Plan,
  fuse : Bool,
  formats? : Array[DType],
) -> Schedule {
  let owners = self.owners(formats?)
  let steps = self.groups(fuse, owners)
  let slots = Array::make(self.nodes.length(), -1)
  for i in 0..<self.input_count {
    slots[i] = i
  }
  let live = Array::make(self.nodes.length(), 0)
  let returned = Array::make(self.nodes.length(), false)
  for out in self.outputs {
    returned[owners[out]] = true
  }
  for step in steps {
    for arg in step.args {
      live[owners[arg]] += 1
    }
  }
  let capacities = []
  let free = []
  let mut output_count = 0
  let mut output_size = 0L
  let mut intermediate_size = 0L
  let mut partials = 0
  let mut dispatches = 0
  for step in steps {
    let result = self.nodes[step.result]
    let elements = product(result.shape)
    // The plugin allocator counts 32-bit words. An odd half count needs
    // one tail word. Avoid adding one to a possibly maximal Int32.
    let size = if result.op is Pack(_) {
      elements / 2 + elements % 2
    } else {
      elements
    }
    if size != 0 {
      dispatches += 1
      if result.op is Scatter(spec) && spec.split_scatter(result.shape) {
        dispatches += 1
      }
    }
    if step.partitions > 1 {
      let n = step.partitions * size
      dispatches += 1
      partials = partials.max(n)
      intermediate_size += n.to_int64()
    }
    let escapes = returned[step.result]
    if escapes {
      output_count += 1
      output_size += size.to_int64()
    } else {
      intermediate_size += size.to_int64()
    }
    // A map reads only its own index. A terminal softmax keeps ownership
    // of each column in the same thread across every pass. Neither needs
    // the old contents after writing. Check last use across ALL aliases.
    let op = self.nodes[step.root].op
    let mut slot = -1
    if op.is_map() || (op is Softmax(_) && step.root == step.result) {
      for arg in step.args {
        let owner = owners[arg]
        if owner >= self.input_count &&
          live[owner] == 1 &&
          !returned[owner] &&
          self.nodes[arg].shape == self.nodes[step.result].shape {
          let candidate = slots[owner] - self.input_count
          if !escapes || capacities[candidate] == size {
            slot = candidate
            break
          }
        }
      }
    }
    if slot < 0 {
      if escapes {
        // A small escaping output must not pin an oversized scratch slot.
        slot = capacities.length()
        capacities.push(size)
      } else {
        slot = reserve_slot(free, capacities, size)
      }
    }
    slots[step.result] = self.input_count + slot
    for arg in step.args {
      let owner = owners[arg]
      live[owner] -= 1
      if live[owner] == 0 &&
        owner >= self.input_count &&
        !returned[owner] &&
        slots[owner] != slots[step.result] {
        free.push(slots[owner] - self.input_count)
      }
    }
  }
  for i, owner in owners {
    slots[i] = slots[owner]
  }
  let partial_slot = self.input_count + capacities.length()
  if partials > 0 {
    capacities.push(partials)
  }
  let mut total = 0L
  for size in capacities {
    total += size.to_int64()
  }
  {
    steps,
    slots,
    capacities,
    partial_slot,
    summary: {
      operations: self.nodes.length() - self.input_count,
      steps: dispatches,
      scratch_slots: capacities.length() - output_count,
      scratch_bytes: (total - output_size) * 4L,
      intermediate_bytes: intermediate_size * 4L,
    },
  }
}
