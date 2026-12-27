///|
test "vector math matches strided scalar paths, including offsets and small values" {
  let inputs = [0.1, 1.0e-10, 0.025, 0.125, 0.5, 1.0, 2.0, 5.0, 10.0]
  let ops : Array[(@tensail.Tensor) -> @tensail.Tensor] = [
    x => x.exp(),
    x => x.expm1(),
    x => x.log(),
    x => x.log1p(),
    x => x.sin(),
    x => x.cos(),
    x => x.tanh(),
  ]
  for dtype in [@tensail.F32, F64] {
    let x = @tensail.tensor(inputs, [9], dtype~).narrow(0, 1, 8)
    for op in ops {
      let expected = op(x.flip(-1)).flip(-1)
      let tol = if dtype == F32 { 3.0e-6 } else { 2.0e-14 }
      assert_close(op(x), expected.to_array(), atol=1.0e-18, rtol=tol)
    }
  }
}

///|
test "unary and activation gradients match centered differences" {
  let ops : Array[(@tensail.Tensor) -> @tensail.Tensor] = [
    x => x.exp(),
    x => x.expm1(),
    x => x.log(),
    x => x.log1p(),
    x => x.sqrt(),
    x => x.reciprocal(),
    x => x.rsqrt(),
    x => x.sin(),
    x => x.cos(),
    x => x.pow(1.75),
    x => x.pow(0),
    x => x.square(),
    x => x.shift(-0.8).abs(),
    x => x.shift(-0.8).relu(),
    x => x.shift(-0.8).leaky_relu(),
    x => x.shift(-0.8).sigmoid(),
    x => x.shift(-0.8).silu(),
    x => x.shift(-0.8).gelu(),
    x => x.shift(-0.8).log_sigmoid(),
    x => x.shift(-0.8).softplus(),
    x => x.shift(-0.8).tanh(),
    x => x.map_with_grad(v => v * v * v, derivative=v => 3 * v * v),
  ]
  for f in ops {
    gradcheck([0.1, 0.7, 1.2, 1.6], [2, 2], x => f(x.t()))
  }
  gradcheck([-3, -0.3, 0, 0.5, 2], [5], x => x.clamp(-0.5, 1))
}

///|
test "activation tails, nondifferentiable points and stable small arguments" {
  let x = @tensail.tensor([-1000, 0, 1000], [3], requires_grad=true)
  assert_close(x.softplus(), [0, 0.6931471805599453, 1000])
  assert_close(x.log_sigmoid(), [-1000, -0.6931471805599453, 0])
  assert_close(x.sigmoid(), [0, 0.5, 1])
  assert_close(x.softplus().sum().backward().get(x), [0, 0.5, 1])
  assert_close(x.relu().sum().backward().get(x), [0, 0, 1])
  assert_close(x.abs().sum().backward().get(x), [-1, 0, 1])
  assert_close(x.pow(0).sum().backward().get(x), [0, 0, 0])
  assert_close(x.clamp(-1000, 0).sum().backward().get(x), [1, 1, 0])
  assert_true(failure(() => x.clamp(1, -1)) is @tensail.InvalidArgument(_))
  let small = @tensail.scalar(1.0e-15, dtype=F64)
  assert_close(small.expm1(), [1.0e-15], atol=1.0e-28, rtol=1.0e-13)
  assert_close(small.log1p(), [1.0e-15], atol=1.0e-28, rtol=1.0e-13)
}

///|
test "activation pullbacks work with strided and broadcast adjoints" {
  let fs : Array[(@tensail.Tensor) -> @tensail.Tensor] = [
    x => x.relu(),
    x => x.tanh(),
    x => x.sigmoid(),
  ]
  let x = @tensail.arange(18, start=-6).reshape([4, 6]).narrow(1, 1, 4).track()
  for f in fs {
    let y = f(x)
    let seed = @tensail.arange(16).reshape([4, 4]).flip(1).t()
    let ref_grad = y.sum().backward().get(x)
    assert_close(y.backward(seed~).get(x), ref_grad.mul(seed).to_array())
    assert_close(
      y.backward(seed=seed.contiguous()).get(x),
      ref_grad.mul(seed).to_array(),
    )
  }
}

///|
test "tiled smooth activations and adjoints agree with strided evaluations" {
  let activations : Array[(@tensail.Tensor) -> @tensail.Tensor] = [
    x => x.sigmoid(),
    x => x.silu(),
    x => x.gelu(),
  ]
  for dtype in [@tensail.F32, F64] {
    let tolerance = if dtype == F32 { 2.0e-6 } else { 1.0e-12 }
    for n in [63, 64, 2048, 4101] {
      let base = @tensail.generate(
        [n + 5],
        i => {
          match i % 139 {
            0 => -1000.0
            1 => 1000.0
            _ => (i % 139 - 70).to_double() * 0.125
          }
        },
        dtype~,
      )
      let x = base.narrow(0, 3, n).track()
      let flipped = x.flip(0).detach().track()
      let seed = @tensail.generate(
        [n],
        i => (i % 7 - 3).to_double() * 0.25,
        dtype~,
      )
      for activation in activations {
        let y = activation(x)
        let z = activation(flipped)
        assert_close(y, z.flip(0).to_array(), atol=tolerance, rtol=tolerance)
        let expected = z.backward(seed=seed.flip(0)).get(flipped).flip(0)
        let actual = y.backward(seed~).get(x)
        assert_close(
          actual,
          expected.to_array(),
          atol=tolerance,
          rtol=tolerance,
        )
      }
    }
  }
}
