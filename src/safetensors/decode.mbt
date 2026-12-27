///|
fn parse_header(data : BytesView) -> Map[String, Json] raise FormatError {
  guard data.length() > 0 && data[0] == b'{' else {
    raise InvalidHeader("header must start with an object")
  }
  let text = @utf8.decode(data) catch {
    _ => raise InvalidHeader("invalid UTF-8")
  }
  let json = @json.parse(text, reject_duplicate_keys=true) catch {
    _ => raise InvalidHeader("malformed JSON or duplicate key")
  }
  guard json is Object(fields) else {
    raise InvalidHeader("expected a JSON object")
  }
  fields
}

///|
/// Decode an archive from memory. Reject unsupported dtypes, duplicate
/// names, invalid metadata, overlapping ranges, gaps and trailing bytes.
pub fn decode(data : BytesView) -> Archive raise FormatError {
  guard data is [u64le(length), ..] && length <= MAX_HEADER_BYTES.to_uint64() else {
    raise InvalidHeader("invalid or excessive header length")
  }
  let start = 8 + length.to_int()
  guard start <= data.length() else { raise InvalidHeader("truncated header") }
  let fields = parse_header(data[8:start])
  let metadata : Map[String, String] = match
    fields.remove_and_get("__metadata__") {
    None => Map([])
    Some(value) =>
      @json.from_json(value) catch {
        _ => raise InvalidHeader("metadata must map strings to strings")
      }
  }
  let entries : Array[(String, Entry)] = []
  for name, value in fields {
    let entry : Entry = @json.from_json(value) catch {
      _ => raise InvalidTensor(name)
    }
    entries.push((name, entry))
  }
  entries.sort_by((a, b) => a.1.data_offsets.compare(b.1.data_offsets))
  let size = data.length() - start
  let mut cursor = 0
  for (name, entry) in entries {
    let (lo, hi) = entry.data_offsets
    guard lo == cursor && hi >= lo && hi <= size else {
      raise InvalidTensor(name)
    }
    cursor = hi
  }
  guard cursor == size else {
    raise InvalidHeader("unreferenced payload bytes")
  }
  let tensors = Map([])
  for (name, entry) in entries {
    let (lo, hi) = entry.data_offsets
    let dtype = entry.precision()
    let tensor = @ts.from_bytes_le(
      data[start + lo:start + hi],
      entry.shape,
      dtype~,
    ) catch {
      _ => raise InvalidTensor(name)
    }
    tensors[name] = tensor
  }
  { tensors, metadata, }
}
