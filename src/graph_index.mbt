///|
/// Symbolic integer input. Its position is independent of the differentiable
/// inputs, so adding a VJP seed leaves index bindings unchanged.
struct IndexExpr {
  graph : Graph
  view : IndexView
}

///|
/// Reshapes preserve logical order. Only expansion can change which source
/// element a flat index denotes. Keep these maps even across later reshapes.
priv struct IndexView {
  slot : Int32
  shape : Array[Int32]
  broadcasts : Array[Layout]
}

///|
priv struct Indexing {
  ids : IndexView
  axis : Int32
  mode : IndexMode
}

///|
priv enum IndexMode {
  Grid
  Select
  Lookup(Int32?, Bool)
}

///|
/// Declare an exact Int32 argument. Supply it with indices= at replay.
pub fn Graph::index_input(
  self : Graph,
  shape : ArrayView[Int32],
) -> IndexExpr raise TensorError {
  ignore(checked_numel(shape))
  let shape = shape.to_owned()
  let slot = self.index_shapes.length()
  self.index_shapes.push(shape)
  { graph: self, view: { slot, shape, broadcasts: [], }, }
}

///|
/// Shapes in index declaration order, independent of Plan::input_shapes.
pub fn Plan::index_shapes(self : Plan) -> Array[Array[Int32]] {
  self.index_shapes.map(s => s.copy())
}

///|
fn Plan::check_index_count(self : Plan, n : Int32) -> Unit raise TensorError {
  guard self.index_shapes.length() == n else {
    raise InvalidArgument(
      "expected \{self.index_shapes.length()} index inputs, got \{n}",
    )
  }
}

///|
fn Plan::check_index_shape(
  self : Plan,
  i : Int32,
  shape : Array[Int32],
) -> Unit raise TensorError {
  guard self.index_shapes[i] == shape else {
    raise ShapeError("shape mismatch for index input \{i}")
  }
}

///|
fn Graph::check_indices(
  self : Graph,
  ids : IndexExpr,
) -> Unit raise TensorError {
  guard physical_equal(self, ids.graph) else {
    raise InvalidArgument("indices belong to another graph")
  }
}

///|
/// Logical dimensions of the integer grid.
pub fn IndexExpr::shape(self : IndexExpr) -> Array[Int32] {
  self.view.shape.copy()
}

///|
/// Change the grid shape in logical order without a device copy.
pub fn IndexExpr::reshape(
  self : IndexExpr,
  shape : ArrayView[Int32],
) -> IndexExpr raise TensorError {
  let shape = inferred_shape(shape, product(self.view.shape))
  { ..self, view: { ..self.view, shape, }, }
}

///|
/// Broadcast an index grid. Repetitions do not require additional storage.
pub fn IndexExpr::broadcast_to(
  self : IndexExpr,
  shape : ArrayView[Int32],
) -> IndexExpr raise TensorError {
  ignore(checked_numel(shape))
  let shape = shape.to_owned()
  let expanded = Layout::dense(self.view.shape).expand(shape)
  if expanded.contiguous {
    return { ..self, view: { ..self.view, shape, }, }
  }
  let broadcasts = self.view.broadcasts + [expanded]
  { ..self, view: { ..self.view, shape, broadcasts, }, }
}

///|
fn Indexing::bind(self : Indexing, args : ArrayView[IndexExpr]) -> Indexing {
  let view = args[self.ids.slot].view
  let ids = {
    ..self.ids,
    slot: view.slot,
    broadcasts: view.broadcasts + self.ids.broadcasts,
  }
  { ..self, ids, }
}

///|
fn IndexView::resolve(
  self : IndexView,
  inputs : ArrayView[Indices],
) -> Indices raise TensorError {
  let mut ids = inputs[self.slot]
  if product(self.shape) == 0 {
    return indices([], self.shape)
  }
  for view in self.broadcasts {
    // Each expansion addresses its source in logical row-major order.
    // Preserve zero strides for the final expansion, e.g. embedding rows.
    if !ids.layout.contiguous {
      ids = indices(ids.to_array(), ids.layout.shape)
    }
    ids = { data: ids.data, layout: view, }
  }
  if self.shape == ids.layout.shape {
    ids
  } else {
    ids.reshape(self.shape)
  }
}

///|
/// For take, a single index replaces a whole slice. Flatten the index
/// dimensions and broadcast only the address map, never the indices.
fn Indexing::grid(self : Indexing, source : Array[Int32]) -> IndexView {
  if self.mode is Grid {
    return self.ids
  }
  let shape = source.copy()
  shape[self.axis] = product(self.ids.shape)
  let strides = Array::make(shape.length(), 0)
  strides[self.axis] = 1
  let view = Layout::view(shape, strides, 0)
  { ..self.ids, shape, broadcasts: self.ids.broadcasts + [view], }
}

///|
/// Gather one value at every coordinate of a same-rank integer grid.
pub fn Expr::gather(
  self : Expr,
  axis : Int32,
  ids : IndexExpr,
) -> Expr raise TensorError {
  self.graph.check_indices(ids)
  let axis = axis_index(axis, self.dims().length())
  check_grid(self.dims(), axis, ids.view.shape)
  let spec = { axis, ids: ids.view, mode: Grid, }
  self.graph.record(Gather(spec), [self.id], ids.view.shape)
}

///|
/// Add every value to its indexed destination, including repeated indices.
pub fn Expr::scatter_add(
  self : Expr,
  axis : Int32,
  ids : IndexExpr,
  values : Expr,
) -> Expr raise TensorError {
  self.graph.check_indices(ids)
  self.graph.check_owner(values)
  let axis = axis_index(axis, self.dims().length())
  check_grid(self.dims(), axis, ids.view.shape)
  guard ids.view.shape == values.dims() else {
    raise ShapeError("scatter indices and values must have the same shape")
  }
  let spec = { axis, ids: ids.view, mode: Grid, }
  self.graph.record(Scatter(spec), [values.id, self.id], self.dims())
}

///|
fn take_shape(
  source : Array[Int32],
  axis : Int32,
  ids : Array[Int32],
) -> Array[Int32] raise TensorError {
  let shape = source[:axis].to_owned() + ids + source[axis + 1:].to_owned()
  ignore(checked_numel(shape))
  shape
}

///|
/// Replace one axis with the shape of the index input.
pub fn Expr::take(
  self : Expr,
  axis : Int32,
  ids : IndexExpr,
) -> Expr raise TensorError {
  self.graph.check_indices(ids)
  let axis = axis_index(axis, self.dims().length())
  let shape = take_shape(self.dims(), axis, ids.view.shape)
  let spec = { axis, ids: ids.view, mode: Select, }
  self.graph.record(Gather(spec), [self.id], shape)
}

///|
/// Select a vector of slices along one axis.
pub fn Expr::index_select(
  self : Expr,
  axis : Int32,
  ids : IndexExpr,
) -> Expr raise TensorError {
  guard ids.view.shape.length() == 1 else {
    raise ShapeError("index_select expects a vector of indices")
  }
  self.take(axis, ids)
}

///|
/// Look up rows of a [vocabulary, channels] table.
pub fn Expr::embedding(
  self : Expr,
  ids : IndexExpr,
  padding_idx? : Int32,
  scale_grad_by_freq~ : Bool = false,
) -> Expr raise TensorError {
  guard self.dims().length() == 2 else {
    raise ShapeError("embedding weights must be a matrix")
  }
  let pad = padding_idx.map(i => index_at(i, self.dims()[0]))
  self.graph.check_indices(ids)
  let shape = take_shape(self.dims(), 0, ids.view.shape)
  let spec = { axis: 0, ids: ids.view, mode: Lookup(pad, scale_grad_by_freq), }
  self.graph.record(Gather(spec), [self.id], shape)
}

///|
/// Reuse the deterministic scatter for both sums and counts. Counts are
/// per vocabulary row, independent of the embedding width.
fn Indexing::pullback(
  self : Indexing,
  g : Expr,
  shape : Array[Int32],
) -> Expr raise TensorError {
  let sum = g.graph.record(Scatter(self), [g.id], shape)
  guard self.mode is Lookup(_, true) else { return sum }
  let ones = g.graph.full(self.ids.shape + [1], 1)
  let counts = g.graph.record(Scatter({ ..self, mode: Select, }), [ones.id], [
    shape[0],
    1,
  ])
  sum.div(counts.clamp(1, @int.MAX_VALUE.to_double()))
}

///|
/// Exactly one contribution to each complete final-axis row, without
/// a base. Its row sum is the input and each output can be read directly.
fn Instruction::single_target(self : Instruction) -> Bool {
  guard self.op is Scatter(spec) &&
    self.args.length() == 1 &&
    spec.mode is Grid &&
    spec.axis == self.shape.length() - 1 &&
    spec.ids.shape[spec.axis] == 1 else {
    return false
  }
  spec.ids.shape[:spec.axis] == self.shape[:spec.axis]
}

///|
/// Append a class dimension to an integer grid.
pub fn IndexExpr::one_hot(
  self : IndexExpr,
  classes : Int32,
) -> Expr raise TensorError {
  guard classes > 0 else { raise ShapeError("class count must be positive") }
  let shape = self.view.shape + [classes]
  ignore(checked_numel(shape))
  let ids = self.reshape(self.view.shape + [1])
  let spec = { axis: self.view.shape.length(), ids: ids.view, mode: Grid, }
  let ones = self.graph.full(ids.view.shape, 1)
  self.graph.record(Scatter(spec), [ones.id], shape)
}
