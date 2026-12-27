///|
/// Serialize a named collection. Wider types precede narrower types to
/// keep tensor offsets naturally aligned without gaps in the data section.
pub fn encode(
  tensors : Map[String, @ts.Tensor],
  metadata? : Map[String, String],
) -> Bytes raise FormatError {
  guard !tensors.contains("__metadata__") else {
    raise InvalidHeader("__metadata__ is reserved")
  }
  let names = tensors.keys().to_array()
  names.sort_by((a, b) => {
    let order = tensors[b].dtype().byte_size() - tensors[a].dtype().byte_size()
    if order == 0 {
      a.compare(b)
    } else {
      order
    }
  })
  let header : Map[String, Json] = Map([])
  if metadata is Some(values) {
    header["__metadata__"] = @json.to_json(values)
  }
  let mut size = 0
  for name in names {
    let tensor = tensors[name]
    let n = tensor.nbytes()
    guard n <= (@int.MAX_VALUE - size).to_int64() else {
      raise InvalidTensor(name)
    }
    let end = size + n.to_int()
    let entry : Entry = {
      dtype: match tensor.dtype() {
        F32 => "F32"
        F64 => "F64"
        F16 => "F16"
        BF16 => "BF16"
      },
      shape: tensor.shape(),
      data_offsets: (size, end),
    }
    header[name] = @json.to_json(entry)
    size = end
  }
  let json = @utf8.encode(Json::object(header).stringify(escape_slash=false))
  guard json.length() <= MAX_HEADER_BYTES else {
    raise InvalidHeader("header exceeds 100 MB")
  }
  let padded = (json.length() + 7) / 8 * 8
  let start = 8 + padded
  guard size <= @int.MAX_VALUE - start else {
    raise InvalidHeader("archive exceeds the MoonBit byte limit")
  }
  let out = FixedArray::make(start + size, b' ')
  out.unsafe_write_uint64_le(0, padded.to_uint64())
  out.blit_from_bytes(8, json, 0, json.length())
  let mut offset = start
  for name in names {
    let tensor = tensors[name]
    tensor.write_bytes_le(out, offset~) catch {
      _ => raise InvalidTensor(name)
    }
    offset += tensor.nbytes().to_int()
  }
  Bytes::from_array(out)
}
