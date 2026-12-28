///|
test "device extrema feed a reusable gather without host transfers" {
  guard @tensail.metal_metrics() is Some(_) else { return }
  let x = @tensail.generate([3, 523, 5], i => (i * 997 % 521).to_double())
  let input = x.to_metal()
  let g = @tensail.Graph()
  let picked = g.input(x.shape()).gather(1, g.index_input([3, 1, 5]))
  let program = g.compile([picked]).metal()
  let before = @tensail.metal_metrics().unwrap()
  let ids = input.argmax(axis=1, keepdim=true)
  let y = program.run([input], indices=[ids])[0]
  let after = @tensail.metal_metrics().unwrap()
  assert_eq(before.downloaded_bytes, after.downloaded_bytes)
  assert_eq(before.uploaded_bytes, after.uploaded_bytes)
  assert_eq(ids.download().to_array(), x.argmax(axis=1).to_array())
  assert_eq(y.download().to_array(), x.max(axis=1).to_array())
  assert_eq(input.argmin().download().to_array(), x.argmin().to_array())
  let nan = 0.0 / 0.0
  let ties = @tensail.tensor([4, 4, nan, 2, nan, 1, 1, 1, 1, 1], [2, 5]).to_metal()
  assert_eq(ties.argmin(axis=-1).download().to_array(), [2, 0])
  assert_eq(ties.argmax(axis=-1).download().to_array(), [2, 0])
  assert_eq(ties.topk(1, largest=false).1.download().to_array(), [3, 0])
  let empty = @tensail.zeros([0, 4]).to_metal()
  assert_true(failure(() => empty.argmax(axis=0)) is @tensail.ShapeError(_))
  assert_eq(empty.argmin(axis=1).shape(), [0])
  assert_eq(@tensail.scalar(1).to_metal().argmax().download().to_array(), [0])
}

///|
test "stable top-k and sorting merge partial tiles, strided axes, compact storage and NaNs" {
  guard @tensail.metal_metrics() is Some(_) else { return }
  let formats = if @tensail.metal_compact_available() {
    [@tensail.F32, F16, BF16]
  } else {
    [@tensail.F32]
  }
  for dtype in formats {
    for
      (width, k) in [
        (7, 0),
        (31, 3),
        (97, 61),
        (256, 255),
        (257, 9),
        (533, 308),
        (1293, 7),
        (1055, 256),
        (1027, 1027),
      ] {
      let x = @tensail.generate(
        [2, width, 3],
        i => (i * i % 187 - 90).to_double(),
        dtype~,
      )
      let device = x.to_metal()
      for largest in [true, false] {
        let (v, idx) = x.topk(k, axis=1, largest~)
        let (out, ids) = device.topk(k, axis=1, largest~)
        assert_eq(out.dtype(), dtype)
        assert_eq(out.shape(), v.shape())
        assert_eq(ids.download().to_array(), idx.to_array())
        assert_eq(out.download().to_array(), v.to_array())
      }
    }
  }
  let data = @tensail.generate([3, 1003], i => {
    if i % 37 == 0 {
      0.0 / 0.0
    } else {
      (i % 3).to_double()
    }
  })
  for descending in [false, true] {
    let want = data.argsort(descending~).to_array()
    let device = data.to_metal()
    assert_eq(device.argsort(descending~).download().to_array(), want)
    assert_eq(device.sort(descending~).1.download().to_array(), want)
  }
}
