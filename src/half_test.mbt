///|
fn compact_bytes(x : @tensail.Tensor) -> Bytes raise {
  let b = FixedArray::make(x.numel() * 2, b'\xff')
  x.write_bytes_le(b)
  Bytes::from_array(b)
}

///|
test "all binary16 and bfloat16 words survive raw storage and non-NaNs round trip through Double" {
  let words = FixedArray::make(131072, b'\x00')
  for i in 0..<65536 {
    words.unsafe_write_uint16_le(2 * i, i.to_uint16())
  }
  let bits = Bytes::from_array(words)
  for dtype in [@tensail.F16, BF16] {
    let a = @tensail.from_bytes_le(bits, [256, 256], dtype~)
    assert_eq(a.nbytes(), 131072L)
    assert_eq(a.dtype(), dtype)
    assert_eq(compact_bytes(a.t().contiguous().t()), bits)
    let wide = a.cast(F64)
    let back = compact_bytes(wide.cast(dtype))
    let values = wide.to_array()
    let inf = if dtype == F16 { 0x7c00 } else { 0x7f80 }
    for i, x in values {
      if (i & 0x7fff) > inf {
        assert_true(x.is_nan())
      } else {
        assert_eq(back[i * 2], bits[i * 2])
        assert_eq(back[i * 2 + 1], bits[i * 2 + 1])
      }
    }
  }
}

///|
test "half encoders handle ties, carry, overflow and tiny negative values" {
  let tiny = 1.0 / 16777216.0
  let mid = 1.0 + 1.0 / 2048.0
  let x = @tensail.tensor(
    [
      0,
      -0.0,
      tiny / 2,
      -tiny,
      tiny * 1.5,
      mid,
      mid + 1.0e-10,
      65504,
      65520,
      -65520,
    ],
    [10],
    dtype=F16,
  )
  assert_eq(
    compact_bytes(x),
    b"\x00\x00\x00\x80\x00\x00\x01\x80\x02\x00\x00\x3c\x01\x3c\xff\x7b\x00\x7c\x00\xfc",
  )
  assert_false(x.all_finite())
  assert_true(x.narrow(0, 1, 7).all_finite())
  let b = @tensail.tensor(
    [1, 1.00390625, 1.0039062501, -2.0, 3.4e38],
    [5],
    dtype=BF16,
  )
  assert_eq(compact_bytes(b), b"\x80\x3f\x80\x3f\x81\x3f\x00\xc0\x80\x7f")
  assert_eq(b.at([3]), -2)
  assert_true(b.at([4]).is_inf())
  assert_true(
    failure(() => @tensail.from_bytes_le(b"\x01", [1], dtype=F16))
    is @tensail.ShapeError(_),
  )
  assert_true(
    failure(() => b.add(@tensail.scalar(1, dtype=F16)))
    is @tensail.DTypeError(_),
  )
}

///|
test "compact views, GEMM, activation and reductions keep shape and gradient precision" {
  for dtype in [@tensail.F16, BF16] {
    let x = @tensail.arange(6, dtype=F32).reshape([2, 3]).track()
    let low = x.cast(dtype)
    let w = @tensail.tensor([0, 1, -1, 1, 0, 1], [2, 3], dtype~).track()
    let b = @tensail.tensor([2, 1], [2], dtype~)
    let y = low.linear(w, bias=b).relu()
    assert_eq(y.dtype(), dtype)
    assert_eq(y.to_array(), [1, 3, 1, 9])
    assert_eq(low.index_select(0, [1, 0, 1]).to_array(), [
      3, 4, 5, 0, 1, 2, 3, 4, 5,
    ])
    assert_eq(low.matmul(w.t()).to_array(), [-1, 2, -1, 8])
    let grads = y.sum().backward()
    assert_eq(grads.get(x).dtype(), F32)
    assert_eq(grads.get(w).dtype(), dtype)
    assert_eq(grads.get(x).to_array(), [1, 1, 0, 1, 1, 0])
    assert_eq(grads.get(w).to_array(), [3, 5, 7, 3, 5, 7])
    let z = low.flip(-1).layer_norm([3]).softmax()
    assert_eq(z.dtype(), dtype)
    assert_close(z, x.flip(-1).layer_norm([3]).softmax().to_array(), atol=0.004)
    let smooth = low.silu().sigmoid().mul(low.tanh()).gelu().mean()
    assert_true(smooth.backward().get(x).all_finite())
    let p = @tensail.ones([1, 1, 2, 2], dtype~).track()
    assert_eq(p.unfold2d((2, 2)).to_array(), [1, 1, 1, 1])
    let avg = p.avg_pool2d((2, 2))
    assert_eq(avg.backward().get(p).to_array(), [0.25, 0.25, 0.25, 0.25])
  }
}

///|
test "accumulation does not repeatedly round to a 16-bit destination" {
  for dtype in [@tensail.F16, BF16] {
    let x = @tensail.ones([4097], dtype~)
    let w = @tensail.ones([4097], dtype~).scale(0.125)
    assert_eq(x.matmul(w).item(), 512.0)
    assert_eq(x.sum().item(), 4096.0)
    assert_eq(x.mean().item(), 1.0)
  }
}

///|
test "Float32 conversion spans agree with the wide codec at every finite half midpoint" {
  let words = FixedArray::make(65536, b'\x00')
  for i in 0..<32768 {
    words.unsafe_write_uint16_le(i * 2, i.to_uint16())
  }
  for dtype in [@tensail.F16, BF16] {
    let n = if dtype == F16 { 0x7c00 } else { 0x7f80 }
    let src = @tensail.from_bytes_le(Bytes::from_array(words), [32768], dtype~)
    let values = src.cast(F64).to_array()
    assert_eq(src.slice(0, 1, n).cast(F32).to_array(), values[1:n].to_owned())
    let samples = [0.0F]
    for i in 1..<n {
      let midpoint = Float::from_double((values[i - 1] + values[i]) / 2)
      let word = midpoint.reinterpret_as_uint()
      for bits in [word - 1U, word, word + 1U] {
        let v = Float::reinterpret_from_uint(bits)
        samples.push(v)
        samples.push(-v)
      }
    }
    samples.append([
      0.0F,
      -0.0F,
      65520.0F,
      -65520.0F,
      Float::reinterpret_from_uint(0x7f7f_ffffU),
    ])
    let x = @tensail.from_floats(samples, [samples.length()]).slice(
      0,
      1,
      samples.length(),
    )
    let actual = compact_bytes(x.cast(dtype))
    let expected = compact_bytes(x.cast(F64).cast(dtype))
    assert_true(actual == expected)
  }
}

///|
test "captured compact linear adds bias before the only rounding of the result" {
  for (dtype, delta) in [(@tensail.F16, 1.0 / 1024), (BF16, 1.0 / 128)] {
    let x = @tensail.full([2, 3, 1], 1.0 + delta, dtype~)
    let w = @tensail.full([1, 1], 1.0 + delta, dtype~)
    let b = @tensail.full([1], -1.0 - 2 * delta, dtype~)
    let y = x.linear(w, bias=b)
    assert_eq(y.to_array(), Array::make(6, delta * delta))
    let p = @tensail.capture([x, w, b], xs => [xs[0].linear(xs[1], bias=xs[2])])
    for fuse in [false, true] {
      assert_eq(p.run([x, w, b], fuse~)[0].to_array(), y.to_array())
    }
    let joint = p.with_gradients([0, 1, 2], seed=true)
    let outputs = joint.run([x, w, b, @tensail.ones(y.shape(), dtype~)])
    assert_eq(outputs[0].to_array(), y.to_array())
    assert_eq(outputs[1].to_array(), Array::make(6, 1.0 + delta))
    assert_eq(
      outputs[2].item(),
      @tensail.scalar(6 * (1.0 + delta), dtype~).item(),
    )
    assert_eq(outputs[3].item(), 6.0)
  }
}
