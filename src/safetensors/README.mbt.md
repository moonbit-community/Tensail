# SafeTensors exchange

Import `"ZSeanYves/tensail" @ts` and `"ZSeanYves/tensail/safetensors"`.
The codec operates on bytes. Your application owns file I/O and the mapping
between names and parameters.

```mbt check
///|
test "store a transposed weight in logical order" {
  let weight = @ts.arange(6).reshape([2, 3]).t().track()
  let bytes = @safetensors.encode({ "head.weight": weight }, metadata={
    "format": "pt",
  })
  let state = @safetensors.decode(bytes)
  let w = state.tensors["head.weight"]
  assert_eq(w.shape(), [3, 2])
  assert_eq(w.to_array(), [0, 3, 1, 4, 2, 5])
  assert_false(w.requires_grad())
}
```

Supported payloads include F16, BF16, F32 and F64. Export materializes views in
row-major order, without graph identity or storage sharing. The decoder
checks the UTF-8 header, duplicate keys, integer shapes, offsets and exact
payload coverage. Header size is limited to 100,000,000 bytes. Whole archives
must fit in a MoonBit byte buffer. For optimizer state use
[`checkpoint` and `restore`](../optim/README.mbt.md).
