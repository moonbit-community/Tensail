///|
extern "c" fn graph_available() -> Bool = "tensail_graph_available"

///|
#borrow(handle)
extern "c" fn graph_valid(handle : MetalHandle) -> Bool = "tensail_graph_valid"

///|
#borrow(data)
extern "c" fn graph_upload(
  data : FixedArray[Float],
  offset : Int32,
  n : Int32,
) -> MetalHandle = "tensail_graph_upload"

///|
extern "c" fn graph_allocate(n : Int32) -> MetalHandle = "tensail_graph_allocate"

///|
#borrow(data)
extern "c" fn graph_upload_indices(
  data : FixedArray[Int32],
  n : Int32,
) -> MetalHandle = "tensail_graph_upload_indices"

///|
#borrow(buffer, out)
extern "c" fn graph_download_indices(
  buffer : MetalHandle,
  out : FixedArray[Int32],
) -> Bool = "tensail_graph_download_indices"

///|
#borrow(buffer, out)
extern "c" fn graph_download(
  buffer : MetalHandle,
  out : FixedArray[Float],
) -> Bool = "tensail_graph_download"

///|
#borrow(source, slots, error)
extern "c" fn graph_compute(
  source : Bytes,
  slots : FixedArray[Int32],
  groups : Int32,
  threads : Int32,
  error : FixedArray[Byte],
) -> MetalHandle = "tensail_graph_compute"

///|
extern "c" fn mps_aligned(m : Int32, n : Int32, k : Int32) -> Bool = "tensail_mps_aligned"

///|
extern "c" fn graph_has_compact() -> Bool = "tensail_graph_has_compact"

///|
extern "c" fn graph_simd_matrix() -> Bool = "tensail_graph_simd_matrix"

///|
#borrow(data)
extern "c" fn graph_upload16(
  data : FixedArray[UInt16],
  offset : Int32,
  n : Int32,
) -> MetalHandle = "tensail_graph_upload16"

///|
#borrow(buffer, out)
extern "c" fn graph_download16(
  buffer : MetalHandle,
  out : FixedArray[UInt16],
) -> Bool = "tensail_graph_download16"

///|
extern "c" fn graph_matmul(
  a : Int32,
  b : Int32,
  c : Int32,
  m : Int32,
  n : Int32,
  k : Int32,
  batches : Int32,
  ta : Bool,
  tb : Bool,
) -> MetalHandle = "tensail_graph_matmul"

///|
#borrow(steps, buffers)
extern "c" fn graph_submit(
  steps : FixedArray[MetalHandle],
  buffers : FixedArray[MetalHandle],
) -> MetalHandle = "tensail_graph_submit"

///|
#borrow(command, error)
extern "c" fn graph_wait(
  command : MetalHandle,
  error : FixedArray[Byte],
) -> Bool = "tensail_graph_wait"

///|
#borrow(out)
extern "c" fn graph_metrics(out : FixedArray[Int64]) -> Unit = "tensail_graph_metrics"

///|
extern "c" fn graph_trim() -> Unit = "tensail_graph_trim"

///|
/// Force initialization of the loader before looking up the graph extension.
let metal_driver : MetalDriver? = if blas_backend == Accelerate &&
  graph_available() {
  Some({
    valid: graph_valid,
    upload: graph_upload,
    allocate: graph_allocate,
    download: graph_download,
    upload_indices: graph_upload_indices,
    download_indices: graph_download_indices,
    compute: graph_compute,
    mps_aligned,
    matmul: graph_matmul,
    compact: graph_has_compact(),
    simd_matrix: graph_simd_matrix(),
    upload16: graph_upload16,
    download16: graph_download16,
    submit: graph_submit,
    wait: graph_wait,
    metrics: graph_metrics,
    trim: graph_trim,
  })
} else {
  None
}
