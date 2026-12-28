///|
/// Four Adam parameters use 3 common + 4 * 7 per-parameter buffers, the
/// Metal limit of 31. Bind ordinary buffers directly through the existing
/// plugin. Only a threadgroup-uniform branch selects the parameter.
const UPDATE_GROUP : Int32 = 4

///|
fn parameter_grid(
  sizes : Array[Int32],
  width : Int32,
  common : Int32,
  pointers : Array[(String, Bool)],
) -> (String, String, Int32) {
  let fields = pointers.map(p => {
    let access = if p.1 { "device" } else { "device const" }
    ("\{access} float *", p.0)
  })
  let mut args = ""
  let mut select = "uint size, local_group;\n"
  for (ty, name) in fields {
    select += "\{ty}\{name};\n"
  }
  let mut start = 0
  let mut slot = common
  for i, size in sizes {
    let end = start + (size - 1) / width + 1
    if i > 0 {
      select += "else "
    }
    if i + 1 < sizes.length() {
      select += "if (group < \{end}u) "
    }
    select += "{ size = \{size}u; local_group = group - \{start}u; "
    for (ty, name) in fields {
      args += "\{ty}a\{slot} [[buffer(\{slot})]], "
      select += "\{name} = a\{slot}; "
      slot += 1
    }
    select += "}\n"
    start = end
  }
  (args, select, start)
}
