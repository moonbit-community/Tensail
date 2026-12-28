///|
/// A fixed rank contract. Equal symbol names denote equal extents across
/// every input. Bounded includes both endpoints. Symbol permits zero.
#derive(Debug, Eq)
pub(all) enum Dim {
  Fixed(Int32)
  Symbol(String)
  Bounded(String, Int32, Int32)
}

///|
/// Counts successful lookups since creation or clear_cache.
#derive(Debug, Eq)
pub struct CacheStats {
  entries : Int32
  hits : Int64
  misses : Int64
  evictions : Int64
}

///|
priv struct Specialization {
  plan : Plan
  mut device : DevicePlan?
}

///|
priv enum DevicePlan {
  Replay(MetalPlan)
  Train(TrainingPlan)
}

///|
/// Integer and floating arguments have separate positional spaces, but
/// share dimension symbols and must specialize together.
priv struct Signature {
  shapes : Array[Array[Int32]]
  index_shapes : Array[Array[Int32]]
  samples : ArrayView[Tensor]?
  grids : ArrayView[Indices]
}

///|
/// Cache concrete plans, never input tensors or in-flight device buffers.
/// Build callbacks are synchronous and must depend only on input shapes.
struct DynamicPlan {
  spec : Array[Array[Dim]]
  index_spec : Array[Array[Dim]]
  build : (Signature) -> Plan raise TensorError
  capacity : Int32
  entries : Array[Specialization]
  mut building : Bool
  mut hits : Int64
  mut misses : Int64
  mut evictions : Int64
}

///|
fn Dim::bounds(self : Dim) -> (Int32, Int32) {
  match self {
    Fixed(n) => (n, n)
    Symbol(_) => (0, @int.MAX_VALUE)
    Bounded(_, lo, hi) => (lo, hi)
  }
}

///|
fn validate_spec(spec : ArrayView[Array[Dim]]) -> Unit raise TensorError {
  let ranges : Map[String, (Int32, Int32)] = Map([])
  for shape in spec {
    let lower = []
    for dim in shape {
      let (lo, hi) = dim.bounds()
      guard lo >= 0 && lo <= hi else {
        raise ShapeError("invalid dimension bounds")
      }
      lower.push(lo)
      if dim is (Symbol(name) | Bounded(name, _, _)) {
        guard !name.is_empty() else { raise ShapeError("empty dimension name") }
        let (a, b) = ranges.get(name).unwrap_or((lo, hi))
        guard lo <= b && hi >= a else {
          raise ShapeError("incompatible bounds for \{name}")
        }
        ranges[name] = (lo.max(a), hi.min(b))
      }
    }
    ignore(checked_numel(lower))
  }
}

///|
fn DynamicPlan::create(
  spec : ArrayView[Array[Dim]],
  capacity : Int32,
  build : (Signature) -> Plan raise TensorError,
  index_spec~ : ArrayView[Array[Dim]] = [],
) -> DynamicPlan raise TensorError {
  guard capacity > 0 else {
    raise InvalidArgument("plan cache capacity must be positive")
  }
  validate_spec(spec.to_owned() + index_spec.to_owned())
  {
    spec: Array::makei(spec.length(), i => spec[i].copy()),
    index_spec: Array::makei(index_spec.length(), i => index_spec[i].copy()),
    capacity,
    build,
    building: false,
    entries: [],
    hits: 0L,
    misses: 0L,
    evictions: 0L,
  }
}

///|
/// Build a symbolic body for each distinct concrete signature. No sample
/// allocations are needed, even to compile a device plan or joint VJP.
pub fn DynamicPlan::DynamicPlan(
  spec : ArrayView[Array[Dim]],
  build : (Graph, Array[Expr]) -> Array[Expr] raise TensorError,
  capacity~ : Int32 = 8,
) -> DynamicPlan raise TensorError {
  DynamicPlan::indexed(spec, [], (graph, xs, _) => build(graph, xs), capacity~)
}

///|
/// Specialize symbolic floating and integer arguments together. Equal
/// dimension names are checked across both sets of inputs.
pub fn DynamicPlan::indexed(
  spec : ArrayView[Array[Dim]],
  index_spec : ArrayView[Array[Dim]],
  build : (Graph, Array[Expr], Array[IndexExpr]) -> Array[Expr] raise TensorError,
  capacity~ : Int32 = 8,
) -> DynamicPlan raise TensorError {
  DynamicPlan::create(
    spec,
    capacity,
    signature => {
      let graph = Graph()
      let inputs = signature.shapes.map(s => graph.input(s))
      let indices = signature.index_shapes.map(s => graph.index_input(s))
      let outputs = build(graph, inputs, indices)
      guard graph.inputs.length() == signature.shapes.length() &&
        graph.index_shapes.length() == signature.index_shapes.length() else {
        raise InvalidArgument(
          "declare all dynamic inputs in the shape contract",
        )
      }
      graph.compile(outputs)
    },
    index_spec~,
  )
}

///|
/// Discard cached plans and reset counters. Previously returned snapshots
/// and submitted device jobs stay valid.
pub fn DynamicPlan::clear_cache(self : DynamicPlan) -> Unit {
  self.entries.clear()
  self.hits = 0L
  self.misses = 0L
  self.evictions = 0L
}

///|
/// Statistics for the shared host and device specialization cache.
pub fn DynamicPlan::stats(self : DynamicPlan) -> CacheStats {
  {
    entries: self.entries.length(),
    hits: self.hits,
    misses: self.misses,
    evictions: self.evictions,
  }
}

///|
fn check_shapes(
  spec : Array[Array[Dim]],
  shapes : ArrayView[Array[Int32]],
  values : Map[String, Int32],
) -> Unit raise TensorError {
  for i, shape in shapes {
    guard shape.length() == spec[i].length() else {
      raise ShapeError("rank mismatch for input \{i}")
    }
    ignore(checked_numel(shape))
    for j, dim in spec[i] {
      let n = shape[j]
      let (lo, hi) = dim.bounds()
      guard n >= lo && n <= hi else {
        raise ShapeError("input \{i} axis \{j} outside [\{lo}, \{hi}]")
      }
      if dim is (Symbol(name) | Bounded(name, _, _)) {
        if values.get(name) is Some(previous) {
          guard previous == n else {
            raise ShapeError(
              "expected \{name}=\{previous} for input \{i} axis \{j}, got \{n}",
            )
          }
        } else {
          values[name] = n
        }
      }
    }
  }
}

///|
fn DynamicPlan::lookup(
  self : DynamicPlan,
  shapes : ArrayView[Array[Int32]],
  index_shapes~ : ArrayView[Array[Int32]] = [],
  samples? : ArrayView[Tensor],
  grids~ : ArrayView[Indices] = [],
) -> Specialization raise TensorError {
  guard !self.building else {
    raise InvalidArgument("recursive plan specialization")
  }
  guard shapes.length() == self.spec.length() else {
    raise InvalidArgument(
      "expected \{self.spec.length()} inputs, got \{shapes.length()}",
    )
  }
  guard index_shapes.length() == self.index_spec.length() else {
    raise InvalidArgument(
      "expected \{self.index_spec.length()} index inputs, got \{index_shapes.length()}",
    )
  }
  // Most workloads repeat the previous shape. An exact match has already
  // passed every guard; no hashing, string construction or binding map.
  for i = self.entries.length() - 1; i >= 0; i = i - 1 {
    let entry = self.entries[i]
    let mut matches = true
    for j, shape in shapes {
      if entry.plan.nodes[j].shape != shape {
        matches = false
        break
      }
    }
    if matches && entry.plan.index_shapes[:] == index_shapes {
      entry.plan.check_precision(samples)
      self.hits += 1L
      if i != self.entries.length() - 1 {
        self.entries.push(self.entries.remove(i))
      }
      return entry
    }
  }
  let values : Map[String, Int32] = Map([])
  check_shapes(self.spec, shapes, values)
  check_shapes(self.index_spec, index_shapes, values)
  self.building = true
  defer {
    self.building = false
  }
  let plan = (self.build)({
    shapes: shapes.to_owned(),
    index_shapes: index_shapes.to_owned(),
    samples,
    grids,
  })
  plan.check_precision(samples)
  // Publish only after shape inference, tracing and input validation succeed.
  let entry = { plan, device: None, }
  self.misses += 1L
  if self.entries.length() == self.capacity {
    ignore(self.entries.remove(0))
    self.evictions += 1L
  }
  self.entries.push(entry)
  entry
}

///|
/// Resolve a shape signature without executing the resulting plan.
pub fn DynamicPlan::specialize(
  self : DynamicPlan,
  shapes : ArrayView[Array[Int32]],
  index_shapes~ : ArrayView[Array[Int32]] = [],
) -> Plan raise TensorError {
  self.lookup(shapes, index_shapes~).plan
}

///|
/// Validate sample inputs and select a snapshot. On a cache hit, no user
/// code is invoked and no element data is inspected.
pub fn DynamicPlan::prepare(
  self : DynamicPlan,
  inputs : ArrayView[Tensor],
  indices~ : ArrayView[Indices] = [],
) -> Plan raise TensorError {
  let shapes = Array::makei(inputs.length(), i => {
    check_dtype(inputs[0], inputs[i])
    inputs[i].layout.shape
  })
  let index_shapes = Array::makei(indices.length(), i => indices[i].layout.shape)
  self.lookup(shapes, index_shapes~, samples=inputs, grids=indices).plan
}

///|
/// Execute a concrete specialization on the host.
pub fn DynamicPlan::run(
  self : DynamicPlan,
  inputs : ArrayView[Tensor],
  indices~ : ArrayView[Indices] = [],
  key? : RandomKey,
  fuse~ : Bool = true,
) -> Array[Tensor] raise TensorError {
  self.prepare(inputs, indices~).run(inputs, indices~, key?, fuse~)
}

///|
/// Lazily compile one device executable per concrete shape signature.
pub fn DynamicPlan::metal(
  self : DynamicPlan,
  shapes : ArrayView[Array[Int32]],
  index_shapes~ : ArrayView[Array[Int32]] = [],
  compact~ : ArrayView[Int32] = [],
) -> MetalPlan raise TensorError {
  let entry = self.lookup(shapes, index_shapes~)
  if entry.device is Some(Replay(executable)) &&
    executable.requested[:] == compact {
    return executable
  }
  let executable = entry.plan.metal(compact~)
  entry.device = Some(Replay(executable))
  executable
}
