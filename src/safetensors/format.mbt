///|
/// Floating-point subset of the SafeTensors format. Tensors in an archive are
/// independent snapshots with no gradient history.
pub struct Archive {
  tensors : Map[String, @ts.Tensor]
  metadata : Map[String, String]
}

///|
#derive(Debug, Eq)
pub(all) suberror FormatError {
  InvalidHeader(String)
  InvalidTensor(String)
  UnsupportedDType(String)
}

///|
const MAX_HEADER_BYTES = 100000000

///|
#derive(@json.ToJson)
priv struct Entry {
  dtype : String
  shape : Array[Int32]
  data_offsets : (Int32, Int32)
}

///|
fn Entry::precision(self : Entry) -> @ts.DType raise FormatError {
  match self.dtype {
    "F32" => F32
    "F64" => F64
    "F16" => F16
    "BF16" => BF16
    unknown => raise UnsupportedDType(unknown)
  }
}
