///|
/// Bytes per stored element.
pub fn DType::byte_size(self : DType) -> Int32 {
  match self {
    F32 => 4
    F64 => 8
    F16 | BF16 => 2
  }
}

///|
/// Bytes required for a dense export of the logical values.
pub fn Tensor::nbytes(self : Tensor) -> Int64 {
  self.numel().to_int64() * self.dtype().byte_size().to_int64()
}

///|
/// Write IEEE-754 bits in little-endian row-major order into a caller-owned
/// byte buffer. The entire destination is checked before any write.
pub fn Tensor::write_bytes_le(
  self : Tensor,
  out : FixedArray[Byte],
  offset~ : Int32 = 0,
) -> Unit raise TensorError {
  capture_forbidden("host read during capture (write_bytes_le)")
  guard offset >= 0 &&
    offset <= out.length() &&
    self.numel() <= (out.length() - offset) / self.dtype().byte_size() else {
    raise IndexError("destination has insufficient room for the tensor")
  }
  match self.buf {
    Compact(_, data) =>
      for i in 0..<self.numel() {
        out.unsafe_write_uint16_le(
          offset + 2 * i,
          data[self.layout.position(i)],
        )
      }
    Singles(data) =>
      for i in 0..<self.numel() {
        out.unsafe_write_uint32_le(
          offset + i * 4,
          data[self.layout.position(i)].reinterpret_as_uint(),
        )
      }
    Doubles(data) =>
      for i in 0..<self.numel() {
        out.unsafe_write_uint64_le(
          offset + i * 8,
          data[self.layout.position(i)].reinterpret_as_uint64(),
        )
      }
  }
}

///|
/// Decode an exact-size, little-endian IEEE-754 byte range into owned storage.
pub fn from_bytes_le(
  data : BytesView,
  shape : ArrayView[Int32],
  dtype~ : DType = F32,
  requires_grad~ : Bool = false,
) -> Tensor raise TensorError {
  let n = checked_numel(shape)
  guard n.to_int64() * dtype.byte_size().to_int64() == data.length().to_int64() else {
    raise ShapeError("byte length does not match shape and precision")
  }
  let buf = match dtype {
    F16 | BF16 =>
      Compact(
        packed_format(dtype),
        FixedArray::makei(n, i => {
          guard data[i * 2:] is [u16le(bits), ..] else {
            raise IndexError("incomplete 16-bit value")
          }
          bits.to_uint16()
        }),
      )
    F32 =>
      Singles(
        FixedArray::makei(n, i => {
          guard data[i * 4:] is [u32le(bits), ..] else {
            raise IndexError("incomplete Float32 value")
          }
          Float::reinterpret_from_uint(bits)
        }),
      )
    F64 =>
      Doubles(
        FixedArray::makei(n, i => {
          guard data[i * 8:] is [u64le(bits), ..] else {
            raise IndexError("incomplete Float64 value")
          }
          bits.reinterpret_as_double()
        }),
      )
  }
  dense(buf, shape.to_owned(), requires_grad~)
}
