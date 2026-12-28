///|
fn conv_values(
  shape : Array[Int32],
  seed : UInt64,
) -> @tensail.Tensor raise @tensail.TensorError {
  @tensail.rand(shape, low=-0.5, high=0.5, rng=@tensail.generator(seed))
}

///|
/// Compare both adjoints against independent eager im2col and fold paths.
/// A nonsymmetric seed distinguishes swapped taps and transposed channels.
fn check_device_conv(
  shape : Array[Int32],
  kernel : Array[Int32],
  groups~ : Int32 = 1,
  stride~ : (Int32, Int32) = (1, 1),
  padding~ : (Int32, Int32) = (0, 0),
  dilation~ : (Int32, Int32) = (1, 1),
  transpose? : (Int32, Int32),
  mixed~ : Bool = false,
) -> Unit raise {
  let x = conv_values(shape, 11UL).flip(-1).track()
  let w = conv_values(kernel, 13UL).track()
  let channels = if transpose is Some(_) {
    groups * kernel[1]
  } else {
    kernel[0]
  }
  let b = conv_values([channels], 15UL).track()
  fn conv(
    xs : Array[@tensail.Tensor],
  ) -> @tensail.Tensor raise @tensail.TensorError {
    if transpose is Some(extra) {
      xs[0].conv_transpose2d(
        xs[1],
        bias=xs[2],
        stride~,
        padding~,
        dilation~,
        groups~,
        output_padding=extra,
      )
    } else {
      xs[0].conv2d(xs[1], bias=xs[2], stride~, padding~, dilation~, groups~)
    }
  }
  let y = conv([x, w, b])
  let seed = conv_values(y.shape(), 17UL)
  let eager = y.backward(seed~)
  let expected = [y, eager.get(x), eager.get(w), eager.get(b)]
  let f = @tensail.capture([x, w, b], xs => [conv(xs)])
  let joint = f.with_gradients([0, 1, 2], seed=true)
  let args = [x.detach(), w.detach(), b.detach(), seed]
  for i, got in joint.run(args) {
    assert_eq(got.shape(), expected[i].shape())
    assert_close(got, expected[i].to_array(), atol=1.0e-5)
  }
  guard @tensail.metal_metrics() is Some(_) else { return }
  let plans = if mixed {
    [joint, joint.autocast(F16), joint.autocast(BF16)]
  } else {
    [joint]
  }
  for plan in plans {
    let host = plan.run(args)
    for fuse in [false, true] {
      let gpu = plan.metal(fuse~, compact=[0, 1, 3])
      let types = gpu.input_dtypes()
      let inputs = Array::makei(args.length(), i => {
        args[i].cast(types[i]).to_metal()
      })
      let before = @tensail.metal_metrics().unwrap()
      let out = gpu.run(inputs)
      let after = @tensail.metal_metrics().unwrap()
      assert_eq(after.steps - before.steps, gpu.summary().steps.to_int64())
      assert_eq(after.uploaded_bytes, before.uploaded_bytes)
      assert_eq(after.downloaded_bytes, before.downloaded_bytes)
      for i, got in out {
        assert_eq(got.shape(), host[i].shape())
        assert_close(got.download(), host[i].to_array(), atol=1.5e-5)
      }
    }
  }
}

///|
test "strided grouped, depthwise and transposed convolution with mixed gradients" {
  // Uneven partial reductions with grouped tiled and direct kernels.
  check_device_conv(
    [2, 34, 13, 11],
    [38, 17, 3, 3],
    groups=2,
    padding=(1, 1),
    mixed=true,
  )
  check_device_conv([3, 8, 9, 13], [7, 8, 2, 3], padding=(1, 1))
  check_device_conv([4, 16, 8, 16], [32, 16, 3, 3], padding=(1, 1), mixed=true)
  check_device_conv(
    [2, 17, 8, 11],
    [35, 17, 3, 3],
    stride=(2, 1),
    padding=(1, 2),
    dilation=(1, 2),
    mixed=true,
  )
  check_device_conv(
    [2, 38, 4, 6],
    [38, 17, 2, 3],
    groups=2,
    stride=(2, 2),
    padding=(1, 1),
    transpose=(1, 0),
  )
  check_device_conv([1, 32, 8, 8], [32, 32, 1, 1])
  check_device_conv(
    [2, 6, 7, 9],
    [10, 3, 2, 3],
    groups=2,
    stride=(2, 1),
    padding=(2, 1),
    dilation=(3, 2),
    mixed=true,
  )
  check_device_conv([3, 5, 6, 7], [5, 1, 3, 3], groups=5, padding=(1, 1))
  check_device_conv(
    [2, 6, 7, 4],
    [6, 2, 3, 2],
    groups=3,
    stride=(3, 2),
    padding=(1, 2),
    dilation=(1, 3),
    transpose=(2, 1),
    mixed=true,
  )
  check_device_conv([0, 2, 5, 7], [3, 2, 1, 1])
}

///|
test "explicit convolutions share window geometry with capture and validate before dispatch" {
  let g = @tensail.Graph()
  let x = g.input([1, 4, 7, 6])
  let w = g.input([8, 2, 3, 2])
  let y = x.conv2d(w, groups=2, stride=(2, 3))
  assert_eq(y.shape(), [1, 8, 3, 2])
  let z = y.conv_transpose2d(w, groups=2, stride=(2, 3), output_padding=(0, 1))
  assert_eq(z.shape(), x.shape())
  assert_true(failure(() => x.conv2d(w)) is @tensail.ShapeError(_))
  assert_true(
    failure(() => y.conv_transpose2d(w, groups=2, output_padding=(1, 0)))
    is @tensail.ShapeError(_),
  )
  let program = g.compile([z])
  let inputs = [conv_values(x.shape(), 21UL), conv_values(w.shape(), 22UL)]
  let host = program.run(inputs)[0]
  guard @tensail.metal_metrics() is Some(_) else { return }
  let out = program.metal().run(inputs.map(a => a.to_metal()))[0]
  assert_close(out.download(), host.to_array())
}

///|
test "sliding window operators and pooling reverse overlapping, gapped and padded windows" {
  let g = @tensail.Graph()
  let x = g.input([2, 3, 6, 9])
  let patch = x.unfold2d((2, 3), stride=(3, 1), padding=(1, 2), dilation=(2, 1))
  let image = patch.fold2d(
    (6, 9),
    (2, 3),
    stride=(3, 1),
    padding=(1, 2),
    dilation=(2, 1),
  )
  check_graph_gradients(g, [x], image)
  assert_eq(g.compile([x.unfold2d((1, 1))]).metal_summary().steps, 0)
  for stride in [(1, 1), (3, 4)] {
    let g = @tensail.Graph()
    let x = g.input([2, 3, 6, 9])
    check_graph_gradients(g, [x], x.max_pool2d((3, 2), stride~, padding=(1, 1)))
    for pad in [true, false] {
      let g = @tensail.Graph()
      let x = g.input([2, 3, 6, 9])
      check_graph_gradients(
        g,
        [x],
        x.avg_pool2d((3, 2), stride~, padding=(1, 1), count_include_pad=pad),
      )
    }
  }
  let data = @tensail.full([1, 3, 5, 7], -2).track()
  fn windows(
    a : @tensail.Tensor,
  ) -> @tensail.Tensor raise @tensail.TensorError {
    a
    .unfold2d((3, 3))
    .fold2d((5, 7), (3, 3))
    .max_pool2d((2, 2), stride=(1, 1), padding=(1, 1))
    .avg_pool2d((2, 2))
  }
  let p = @tensail.capture([data], xs => [windows(xs[0]).sum()]).with_gradients([
      0,
    ],
  )
  let expected = windows(data).sum()
  let grad = expected.backward().get(data)
  assert_eq(p.run([data])[1].to_array(), grad.to_array())
  if @tensail.metal_metrics() is Some(_) {
    compare_metal(p, [data.detach()])
  }
}
