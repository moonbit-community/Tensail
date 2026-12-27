///|
test "decode an archive produced by safetensors.numpy 0.8.0" {
  let bytes = @base64.decode(
    "yAAAAAAAAAB7Il9fbWV0YWRhdGFfXyI6eyJmb3JtYXQiOiJwdCJ9LCJiIjp7ImR0eXBlIjoiRjY0Iiwic2hhcGUiOltdLCJkYXRhX29mZnNldHMiOlswLDhdfSwiZW1wdHkiOnsiZHR5cGUiOiJGMzIiLCJzaGFwZSI6WzQsMF0sImRhdGFfb2Zmc2V0cyI6WzgsOF19LCJ3Ijp7ImR0eXBlIjoiRjMyIiwic2hhcGUiOlsyLDJdLCJkYXRhX29mZnNldHMiOls4LDI0XX19IAAAAAAAAALAAAAAQAAAwL8AAEBAAAAAPg==",
  )
  let model = @safetensors.decode(bytes)
  assert_eq(model.metadata["format"], "pt")
  assert_eq(model.tensors["w"].dtype(), F32)
  assert_eq(model.tensors["w"].to_array(), [2, -1.5, 3, 0.125])
  assert_eq(model.tensors["b"].dtype(), F64)
  assert_eq(model.tensors["b"].shape(), [])
  assert_eq(model.tensors["b"].item(), -2.25)
  assert_eq(model.tensors["empty"].shape(), [4, 0])
}

///|
test "safe tensor roundtrip exports logical order and discards graph identity" {
  let x = @ts.arange(6).reshape([2, 3]).track()
  let tensors = {
    "编码器.weight": x.flip(0).t(),
    "half": x.cast(F16).flip(1),
    "brain": x.cast(BF16).t(),
    "expand": @ts.scalar(1.0 / 3.0, dtype=F64).broadcast_to([3]),
    "empty": @ts.zeros([0]),
  }
  let data = @safetensors.encode(tensors, metadata={ "µ": "例子" })
  let archive = @safetensors.decode(data)
  assert_eq(archive.metadata["µ"], "例子")
  assert_eq(archive.tensors["编码器.weight"].to_array(), [3, 0, 4, 1, 5, 2])
  assert_false(archive.tensors["编码器.weight"].requires_grad())
  for name, value in tensors {
    let t = archive.tensors[name]
    assert_eq(t.dtype(), value.dtype())
    assert_eq(t.shape(), value.shape())
    assert_eq(t.to_array(), value.to_array())
  }
}

///|
fn malformed(bytes : BytesView) -> Bool {
  try {
    ignore(@safetensors.decode(bytes))
    false
  } catch {
    _ => true
  }
}

///|
fn archive(header : String, payload : Int32) -> Bytes {
  let data = @utf8.encode(header)
  let result = FixedArray::make(8 + data.length() + payload, b'\x00')
  result.unsafe_write_uint64_le(0, data.length().to_uint64())
  result.blit_from_bytes(8, data, 0, data.length())
  Bytes::from_array(result)
}

///|
test "reject malformed and inconsistent files before exposing tensors" {
  let valid = @safetensors.encode({ "a": @ts.scalar(3) })
  for i in 0..<valid.length() {
    assert_true(malformed(valid[:i]))
  }
  assert_true(malformed(b"\xff\xff\xff\xff\xff\xff\xff\xff"))
  assert_true(malformed(archive("{}", 1)))
  assert_true(malformed(archive("{\"__metadata__\":{\"a\":3}}", 0)))
  assert_true(
    malformed(
      archive(
        "{\"a\":{\"dtype\":\"U8\",\"shape\":[2],\"data_offsets\":[0,2]}}", 2,
      ),
    ),
  )
  assert_true(
    malformed(
      archive(
        "{\"x\":{\"dtype\":\"F32\",\"shape\":[-1],\"data_offsets\":[0,4]}}", 4,
      ),
    ),
  )
  assert_true(
    malformed(
      archive(
        "{\"x\":{\"dtype\":\"F64\",\"shape\":[65536,65536],\"data_offsets\":[0,4]}}",
        4,
      ),
    ),
  )
  let one = "{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}"
  assert_true(malformed(archive("{\"a\":\{one},\"b\":\{one}}", 4)))
  assert_true(malformed(archive("{\"a\":\{one},\"a\":\{one}}", 4)))
  assert_true(
    malformed(
      archive(
        "{\"a\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[4,8]}}", 8,
      ),
    ),
  )
}

///|
test "shape and offset values must be unsigned JSON integer tokens" {
  for token in ["1.0", "1e0", "1.0000000000000000001", "2147483648"] {
    let header = "{\"w\":{\"dtype\":\"F32\",\"shape\":[\{token}],\"data_offsets\":[0,4]}}"
    assert_true(malformed(archive(header, 4)))
  }
  for token in ["-0", "0.0", "0e0"] {
    let header = "{\"w\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[\{token},4]}}"
    assert_true(malformed(archive(header, 4)))
  }
}
