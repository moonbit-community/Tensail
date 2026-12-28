///|
/// An append-only builder for fixed-shape tensor programs. Edges are indices
/// into the builder, so recording has no ownership cycles or implicit tape.
struct Graph {
  nodes : Array[Instruction]
  inputs : Array[Int32]
  index_shapes : Array[Array[Int32]]
  mut sites : Int32
}

///|
/// A symbolic value. It never refers to user data or an autograd node.
struct Expr {
  graph : Graph
  id : Int32
}

///|
priv struct Instruction {
  op : Operation
  args : Array[Int32]
  shape : Array[Int32]
}

///|
priv enum Operation {
  Input
  Fill(Double)
  Random(Int32, Draw)
  Reshape(copy~ : Bool)
  Contiguous
  Detach
  Expand
  Permute(Array[Int32])
  Slice(AxisSlice)
  ScatterSlice(AxisSlice)
  Gather(Indexing)
  Scatter(Indexing)
  Map(Pointwise)
  Zip(Binary)
  Pack(Half)
  Matmul(GemmShape)
  Convolve(Conv2d, ConvResult)
  Patches(Window, Window, Bool)
  Pooling(Window, Window, Pool)
  PoolGrad(Window, Window, Pool)
  Affine(GemmShape)
  Sum(axes~ : Array[Int32], keepdim~ : Bool, mean~ : Bool)
  Softmax(Normalization)
  Normalize(suffix~ : Array[Int32], eps~ : Double, center~ : Bool)
  NormGrad(suffix~ : Array[Int32], eps~ : Double, center~ : Bool)
}

///|
priv enum Pointwise {
  Scalar(ScalarOp)
  Tanh
  Sigmoid
  Silu
  Gelu
  GeluSlope
  Positive
  Softplus
  Absolute
  AbsSlope
  Clamp(Double, Double)
  ClampSlope(Double, Double)
  Exp
  Log
}

///|
/// Start an independent graph. A graph can be extended after compilation.
pub fn Graph::Graph() -> Graph {
  { nodes: [], inputs: [], index_shapes: [], sites: 0, }
}

///|
fn Graph::record(
  self : Graph,
  op : Operation,
  args : Array[Int32],
  shape : Array[Int32],
) -> Expr {
  let id = self.nodes.length()
  if op is Input {
    self.inputs.push(id)
  }
  self.nodes.push({ op, args, shape, })
  { graph: self, id, }
}

///|
/// Declare a positional input. The caller may reuse or change the shape array.
pub fn Graph::input(
  self : Graph,
  shape : ArrayView[Int32],
) -> Expr raise TensorError {
  ignore(checked_numel(shape))
  self.record(Input, [], shape.to_owned())
}

///|
fn Expr::dims(self : Expr) -> Array[Int32] {
  self.graph.nodes[self.id].shape
}

///|
/// Inferred dimensions, available before running or allocating tensor data.
pub fn Expr::shape(self : Expr) -> Array[Int32] {
  self.dims().copy()
}

///|
fn Graph::check_owner(self : Graph, expr : Expr) -> Unit raise TensorError {
  guard physical_equal(self, expr.graph) else {
    raise InvalidArgument("expression belongs to another graph")
  }
}

///|
fn Expr::zip(self : Expr, rhs : Expr, op : Binary) -> Expr raise TensorError {
  self.graph.check_owner(rhs)
  let shape = broadcast_shape(self.dims(), rhs.dims())
  self.graph.record(Zip(op), [self.id, rhs.id], shape)
}

///|
/// Elementwise addition with right-aligned broadcasting.
pub fn Expr::add(self : Expr, rhs : Expr) -> Expr raise TensorError {
  self.zip(rhs, Plus)
}

///|
/// Elementwise subtraction with right-aligned broadcasting.
pub fn Expr::sub(self : Expr, rhs : Expr) -> Expr raise TensorError {
  self.zip(rhs, Minus)
}

///|
/// Elementwise multiplication with right-aligned broadcasting.
pub fn Expr::mul(self : Expr, rhs : Expr) -> Expr raise TensorError {
  self.zip(rhs, Times)
}

///|
/// Elementwise division with right-aligned broadcasting.
pub fn Expr::div(self : Expr, rhs : Expr) -> Expr raise TensorError {
  self.zip(rhs, Divide)
}

///|
fn Expr::pointwise(self : Expr, op : Pointwise) -> Expr {
  self.graph.record(Map(op), [self.id], self.dims())
}

///|
/// Multiply every element by a scalar.
pub fn Expr::scale(self : Expr, factor : Double) -> Expr {
  self.pointwise(Scalar(Scale(factor)))
}

///|
/// Add a scalar to every element.
pub fn Expr::shift(self : Expr, delta : Double) -> Expr {
  self.pointwise(Scalar(Shift(delta)))
}

///|
/// Elementwise square.
pub fn Expr::square(self : Expr) -> Expr {
  self.pointwise(Scalar(Squared))
}

///|
/// Rectified linear unit.
pub fn Expr::relu(self : Expr) -> Expr {
  self.pointwise(Scalar(Rectify))
}

///|
/// Stable log(1 + exp(x)).
pub fn Expr::softplus(self : Expr) -> Expr {
  self.pointwise(Softplus)
}

///|
/// Absolute value with zero derivative at the origin.
pub fn Expr::abs(self : Expr) -> Expr {
  self.pointwise(Absolute)
}

///|
/// Restrict values to a closed interval. Both endpoints pass gradients.
pub fn Expr::clamp(
  self : Expr,
  low : Double,
  high : Double,
) -> Expr raise TensorError {
  check_limits(low, high)
  self.pointwise(Clamp(low, high))
}

///|
/// Hyperbolic tangent.
pub fn Expr::tanh(self : Expr) -> Expr {
  self.pointwise(Tanh)
}

///|
/// Logistic sigmoid.
pub fn Expr::sigmoid(self : Expr) -> Expr {
  self.pointwise(Sigmoid)
}

///|
/// Sigmoid linear unit.
pub fn Expr::silu(self : Expr) -> Expr {
  self.pointwise(Silu)
}

///|
/// GELU with the same tanh approximation as Tensor::gelu.
pub fn Expr::gelu(self : Expr) -> Expr {
  self.pointwise(Gelu)
}

///|
/// Natural exponential.
pub fn Expr::exp(self : Expr) -> Expr {
  self.pointwise(Exp)
}

///|
/// Natural logarithm.
pub fn Expr::log(self : Expr) -> Expr {
  self.pointwise(Log)
}

///|
/// Square root.
pub fn Expr::sqrt(self : Expr) -> Expr {
  self.pointwise(Scalar(Root))
}

///|
/// Matrix multiplication with optional transposition of the final two axes.
/// Leading axes broadcast. Vectors follow Tensor::matmul promotion rules.
pub fn Expr::matmul(
  self : Expr,
  rhs : Expr,
  transpose_a~ : Bool = false,
  transpose_b~ : Bool = false,
) -> Expr raise TensorError {
  self.product(rhs, transpose_a, transpose_b, None)
}

///|
fn Expr::product(
  self : Expr,
  rhs : Expr,
  transpose_a : Bool,
  transpose_b : Bool,
  bias : Expr?,
) -> Expr raise TensorError {
  self.graph.check_owner(rhs)
  let (a, ta) = self.gemm_operand(transpose_a)
  let (b, tb) = rhs.gemm_operand(transpose_b)
  let dims = gemm_shape(a.dims(), b.dims(), ta, tb)
  match bias {
    None => self.graph.record(Matmul(dims), [a.id, b.id], dims.output)
    Some(c) => self.graph.record(Affine(dims), [a.id, b.id, c.id], dims.output)
  }
}

///|
/// Affine projection with weight shape [out, in] and optional bias [out].
pub fn Expr::linear(
  self : Expr,
  weight : Expr,
  bias? : Expr,
) -> Expr raise TensorError {
  if bias is Some(b) {
    self.graph.check_owner(b)
  }
  ignore(linear_width(self.dims(), weight.dims(), bias.map(b => b.dims())))
  // Keep the bias inside the rounding boundary of a compact host result.
  self.product(weight, false, true, bias)
}

///|
fn Expr::reduce_sum(
  self : Expr,
  axes : ArrayView[Int32],
  keepdim : Bool,
  mean : Bool,
) -> Expr raise TensorError {
  let layout = Layout::dense(self.dims())
  if axes.is_empty() {
    return self
  }
  let r = reduction(layout, axes)
  let shape = if keepdim { r.keep } else { r.outer.shape }
  self.graph.record(
    Sum(axes=axes.to_owned(), keepdim~, mean~),
    [self.id],
    shape,
  )
}

///|
/// Sum over one axis or all elements.
pub fn Expr::sum(
  self : Expr,
  axis? : Int32,
  keepdim~ : Bool = false,
) -> Expr raise TensorError {
  self.reduce_sum(selected_axes(self.dims().length(), axis), keepdim, false)
}

///|
/// Reduce a set of distinct axes in one sum, including nonadjacent axes.
pub fn Expr::sum_axes(
  self : Expr,
  axes : ArrayView[Int32],
  keepdim~ : Bool = false,
) -> Expr raise TensorError {
  self.reduce_sum(axes, keepdim, false)
}

///|
/// Arithmetic mean over one axis or all elements.
pub fn Expr::mean(
  self : Expr,
  axis? : Int32,
  keepdim~ : Bool = false,
) -> Expr raise TensorError {
  self.reduce_sum(selected_axes(self.dims().length(), axis), keepdim, true)
}

///|
/// Average over distinct axes, dividing once by the full reduction size.
pub fn Expr::mean_axes(
  self : Expr,
  axes : ArrayView[Int32],
  keepdim~ : Bool = false,
) -> Expr raise TensorError {
  self.reduce_sum(axes, keepdim, true)
}

///|
/// Stable softmax along the last axis.
pub fn Expr::softmax(self : Expr) -> Expr {
  self.graph.record(Softmax(Probabilities), [self.id], self.dims())
}

///|
/// Stable log-softmax along the last axis.
pub fn Expr::log_softmax(self : Expr) -> Expr {
  self.graph.record(Softmax(LogProbabilities), [self.id], self.dims())
}

///|
/// Normalize [..., queries, keys] over columns satisfying key - query <= diagonal.
pub fn Expr::causal_softmax(
  self : Expr,
  diagonal~ : Int32 = 0,
) -> Expr raise TensorError {
  check_causal_rank(self.dims().length())
  self.graph.record(Softmax(Causal(diagonal)), [self.id], self.dims())
}

///|
/// A constant, evaluated in the common input precision (Float32 for a plan
/// without inputs). Constants require no host-to-device transfer.
pub fn Graph::full(
  self : Graph,
  shape : ArrayView[Int32],
  value : Double,
) -> Expr raise TensorError {
  ignore(checked_numel(shape))
  self.record(Fill(value), [], shape.to_owned())
}

///|
/// Reuse this value without differentiating through its producer.
/// On Metal this is a storage alias and never needs a separate kernel.
pub fn Expr::detach(self : Expr) -> Expr {
  if self.graph.nodes[self.id].op is Detach {
    return self
  }
  self.graph.record(Detach, [self.id], self.dims())
}

///|
/// Change shape without changing logical element order. A dense device
/// reshape always shares the storage of its source.
pub fn Expr::reshape(
  self : Expr,
  shape : ArrayView[Int32],
) -> Expr raise TensorError {
  let dims = inferred_shape(shape, product(self.dims()))
  if dims == self.dims() {
    return self
  }
  self.graph.record(Reshape(copy=true), [self.id], dims)
}

///|
/// Right-aligned expansion. Metal fuses eligible broadcasts into their users.
pub fn Expr::broadcast_to(
  self : Expr,
  shape : ArrayView[Int32],
) -> Expr raise TensorError {
  ignore(checked_numel(shape))
  let dims = shape.to_owned()
  if dims == self.dims() {
    return self
  }
  ignore(Layout::dense(self.dims()).expand(dims))
  self.graph.record(Expand, [self.id], dims)
}

///|
fn Expr::normalize(
  self : Expr,
  normalized_shape : ArrayView[Int32],
  eps : Double,
  center : Bool,
) -> Expr raise TensorError {
  ignore(normalized_width(self.dims(), normalized_shape, eps))
  let suffix = normalized_shape.to_owned()
  self.graph.record(Normalize(suffix~, eps~, center~), [self.id], self.dims())
}

///|
/// Population layer normalization over the given shape suffix.
/// Multiply and add a broadcast weight and bias for an affine layer.
pub fn Expr::layer_norm(
  self : Expr,
  normalized_shape : ArrayView[Int32],
  eps~ : Double = 1.0e-5,
) -> Expr raise TensorError {
  self.normalize(normalized_shape, eps, true)
}

///|
/// Root mean square normalization over the given shape suffix.
pub fn Expr::rms_norm(
  self : Expr,
  normalized_shape : ArrayView[Int32],
  eps~ : Double = 1.0e-6,
) -> Expr raise TensorError {
  self.normalize(normalized_shape, eps, false)
}
