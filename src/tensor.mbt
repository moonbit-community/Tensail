///|
/// Physical storage precision. Operations on two tensors require a matching dtype.
#derive(Debug, Eq)
pub(all) enum DType {
  F32
  F64
  F16
  BF16
}

///|
priv enum Buffer {
  Singles(FixedArray[Float])
  Doubles(FixedArray[Double])
  Compact(Half, FixedArray[UInt16])
}

///|
fn Buffer::filled(n : Int32, value : Double, dtype : DType) -> Buffer {
  match dtype {
    F32 => Singles(FixedArray::make(n, Float::from_double(value)))
    F64 => Doubles(FixedArray::make(n, value))
    F16 | BF16 => {
      let kind = packed_format(dtype)
      Compact(kind, FixedArray::make(n, kind.pack(value)))
    }
  }
}

///|
fn Buffer::read(self : Buffer, i : Int32) -> Double {
  match self {
    Singles(data) => data[i].to_double()
    Doubles(data) => data[i]
    Compact(kind, data) => kind.unpack(data[i])
  }
}

///|
/// Only unpublished output buffers may be written.
fn Buffer::write(self : Buffer, i : Int32, value : Double) -> Unit {
  match self {
    Singles(data) => data[i] = Float::from_double(value)
    Doubles(data) => data[i] = value
    Compact(kind, data) => data[i] = kind.pack(value)
  }
}

///|
/// An immutable, strided view of floating-point storage and an optional gradient edge.
struct Tensor {
  buf : Buffer
  layout : Layout
  node : Node?
  // Intermediate values carry their own provenance while capturing. The
  // graph holds no back-reference, so dead activations can be reclaimed.
  trace : Expr?
}

///|
fn dense(
  buf : Buffer,
  shape : Array[Int32],
  requires_grad~ : Bool = false,
) -> Tensor {
  {
    buf,
    layout: Layout::dense(shape),
    trace: None,
    node: if requires_grad {
      Some(new_node([]))
    } else {
      None
    },
  }
}

///|
/// Copy row-major data into a tensor. By default the values are stored as Float32.
pub fn tensor(
  data : ArrayView[Double],
  shape : ArrayView[Int32],
  dtype~ : DType = F32,
  requires_grad~ : Bool = false,
) -> Tensor raise TensorError {
  check_length(data.length(), shape)
  let buf = match dtype {
    F32 =>
      Singles(
        FixedArray::makei(data.length(), i => Float::from_double(data[i])),
      )
    F64 => Doubles(FixedArray::from_array(data))
    F16 | BF16 => packed_format(dtype).generate(data.length(), i => data[i])
  }
  dense(buf, shape.to_owned(), requires_grad~)
}

///|
fn check_length(n : Int32, shape : ArrayView[Int32]) -> Unit raise TensorError {
  let expected = checked_numel(shape)
  guard expected == n else {
    raise ShapeError("expected \{expected} values, got \{n}")
  }
}

///|
/// Copy row-major Float32 values without converting through Double.
pub fn from_floats(
  data : ArrayView[Float],
  shape : ArrayView[Int32],
  requires_grad~ : Bool = false,
) -> Tensor raise TensorError {
  check_length(data.length(), shape)
  dense(Singles(FixedArray::from_array(data)), shape.to_owned(), requires_grad~)
}

///|
/// A rank-zero tensor.
pub fn scalar(
  value : Double,
  dtype~ : DType = F32,
  requires_grad~ : Bool = false,
) -> Tensor {
  dense(Buffer::filled(1, value, dtype), [], requires_grad~).constant(value)
}

///|
/// Private staging for operations that will overwrite part of the result.
/// A zeroed destination is not a constant in the recorded graph.
fn allocate_filled(
  shape : ArrayView[Int32],
  value : Double,
  dtype~ : DType,
  requires_grad~ : Bool = false,
) -> Tensor raise TensorError {
  let n = checked_numel(shape)
  dense(Buffer::filled(n, value, dtype), shape.to_owned(), requires_grad~)
}

///|
/// Fill a new dense tensor with a constant.
pub fn full(
  shape : ArrayView[Int32],
  value : Double,
  dtype~ : DType = F32,
  requires_grad~ : Bool = false,
) -> Tensor raise TensorError {
  allocate_filled(shape, value, dtype~, requires_grad~).constant(value)
}

///|
/// Allocate zeros in the requested shape.
pub fn zeros(
  shape : ArrayView[Int32],
  dtype~ : DType = F32,
  requires_grad~ : Bool = false,
) -> Tensor raise TensorError {
  full(shape, 0.0, dtype~, requires_grad~)
}

///|
/// Allocate ones in the requested shape.
pub fn ones(
  shape : ArrayView[Int32],
  dtype~ : DType = F32,
  requires_grad~ : Bool = false,
) -> Tensor raise TensorError {
  full(shape, 1.0, dtype~, requires_grad~)
}

///|
/// A copy of the logical dimensions. Rank-zero tensors have shape [].
pub fn Tensor::shape(self : Tensor) -> Array[Int32] {
  self.layout.shape.copy()
}

///|
/// The number of dimensions.
pub fn Tensor::rank(self : Tensor) -> Int32 {
  self.layout.shape.length()
}

///|
/// Extent along one axis. Negative axes count from the end.
pub fn Tensor::size(self : Tensor, axis : Int32) -> Int32 raise TensorError {
  self.layout.shape[axis_index(axis, self.rank())]
}

///|
/// Element strides, in the same order as the dimensions.
pub fn Tensor::strides(self : Tensor) -> Array[Int32] {
  capture_barrier("capture cannot depend on strides")
  self.layout.strides.copy()
}

///|
/// Number of logical elements, counting repetitions in a broadcast view.
pub fn Tensor::numel(self : Tensor) -> Int32 {
  self.layout.len
}

///|
/// Whether the elements are adjacent in row-major order.
pub fn Tensor::is_contiguous(self : Tensor) -> Bool {
  capture_barrier("capture cannot depend on storage layout")
  self.layout.contiguous
}

///|
/// Whether two tensors refer to the same allocation, possibly at different offsets.
pub fn Tensor::shares_storage(self : Tensor, other : Tensor) -> Bool {
  capture_barrier("host read during capture (shares_storage)")
  physical_equal(self.buf, other.buf)
}

///|
/// Storage precision.
pub fn Tensor::dtype(self : Tensor) -> DType {
  capture_barrier("capture cannot depend on dtype")
  self.buf.dtype()
}

///|
fn Buffer::dtype(self : Buffer) -> DType {
  match self {
    Singles(_) => F32
    Doubles(_) => F64
    Compact(kind, _) => kind.dtype()
  }
}

///|
fn check_dtype(a : Tensor, b : Tensor) -> Unit raise TensorError {
  guard a.buf.dtype() == b.buf.dtype() else {
    raise DTypeError("mixed precision requires an explicit cast")
  }
}

///|
/// Read one element. Negative indices count from the end of an axis.
pub fn Tensor::at(
  self : Tensor,
  indices : ArrayView[Int32],
) -> Double raise TensorError {
  capture_forbidden("host read during capture (at)")
  self.buf.read(self.layout.locate(indices))
}

///|
/// Extract the only element, regardless of rank.
pub fn Tensor::item(self : Tensor) -> Double raise TensorError {
  capture_forbidden("host read during capture (item)")
  guard self.numel() == 1 else {
    raise ShapeError("item requires exactly one element")
  }
  self.buf.read(self.layout.offset)
}

///|
/// Copy values in logical row-major order.
pub fn Tensor::to_array(self : Tensor) -> Array[Double] {
  capture_barrier("host read during capture (to_array)")
  Array::makei(self.numel(), i => self.buf.read(self.layout.position(i)))
}

///|
/// Copy values in logical row-major order, rounding to Float32.
pub fn Tensor::to_floats(self : Tensor) -> Array[Float] {
  capture_barrier("host read during capture (to_floats)")
  Array::makei(self.numel(), i => {
    Float::from_double(self.buf.read(self.layout.position(i)))
  })
}

///|
/// Rectangular identity matrix. The default is square.
pub fn eye(
  rows : Int32,
  cols? : Int32,
  dtype~ : DType = F32,
  requires_grad~ : Bool = false,
) -> Tensor raise TensorError {
  let n = cols.unwrap_or(rows)
  let out = allocate_filled([rows, n], 0.0, dtype~, requires_grad~)
  for i in 0..<rows.min(n) {
    out.buf.write(i * n + i, 1.0)
  }
  out
}
