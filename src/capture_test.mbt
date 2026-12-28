///|
test "capture a tensor forward, rebind strided inputs and compile its VJP" {
  let x = @tensail.zeros([2, 3])
  let w = @tensail.zeros([4, 3])
  let b = @tensail.zeros([4])
  let plan = @tensail.capture([x, w, b], xs => {
    let logits = xs[0].linear(xs[1], bias=xs[2]).layer_norm([4]).gelu()
    let loss = logits.log_softmax().square().mean()
    [loss, logits, xs[0], logits]
  })
  let a = @tensail.arange(6).reshape([3, 2]).t().track()
  let k = @tensail.arange(12).reshape([4, 3]).flip(1).track()
  let c = @tensail.arange(4).track()
  let logits = a.linear(k, bias=c).layer_norm([4]).gelu()
  let loss = logits.log_softmax().square().mean()
  let direct = loss.backward()
  let joint = plan.with_gradients([0, 2, 1])
  let result = joint.run([a, k, c])
  assert_close(result[0], loss.to_array())
  assert_close(result[1], logits.to_array())
  assert_true(result[2].shares_storage(a))
  assert_true(result[3].shares_storage(result[1]))
  for i, input in [a, c, k] {
    assert_close(result[4 + i], direct.get(input).to_array())
    assert_false(result[4 + i].requires_grad())
  }
  assert_true(
    failure(() => plan.with_gradients([0], output=1))
    is @tensail.GradientError(_),
  )
  assert_true(
    failure(() => plan.with_gradients([-1])) is @tensail.IndexError(_),
  )
  assert_true(
    failure(() => plan.with_gradients([1], output=4)) is @tensail.IndexError(_),
  )
}

///|
test "duplicate arguments, aliased views and stop gradients are distinct" {
  let a = @tensail.arange(4)
  let p = @tensail.capture([a, a, a.flip(0)], xs => {
    [xs[0].mul(xs[1].detach()).add(xs[2])]
  })
  let args = [a, a.scale(2), a.scale(3)]
  assert_eq(p.run(args)[0].to_array(), [0.0, 5.0, 14.0, 27.0])
  assert_true(
    failure(() => p.with_gradients([1], seed=true)) is @tensail.GradientError(_),
  )
  let vjp = p.with_gradients([0, 2], seed=true)
  let result = vjp.run([..args, a.shift(1)])
  assert_eq(result[1].to_array(), [0.0, 4.0, 12.0, 24.0])
  assert_eq(result[2].to_array(), [1.0, 2.0, 3.0, 4.0])
  assert_true(
    failure(() => @tensail.capture([a, a], _ => [a]))
    is @tensail.CaptureError(_),
  )
}

///|
test "data-dependent code and missing inputs fail closed, then capture recovers" {
  let x = @tensail.scalar(1)
  let y = @tensail.scalar(5)
  assert_true(
    failure(() => @tensail.capture([x], xs => [xs[0].add(y)]))
    is @tensail.CaptureError(_),
  )
  assert_true(
    failure(() => @tensail.capture([x], xs => [xs[0].sin()]))
    is @tensail.CaptureError(_),
  )
  assert_true(
    failure(() => {
      @tensail.capture([x], xs => {
        [xs[0].map_with_grad(v => v.abs(), derivative=v => v.signum())]
      })
    })
    is @tensail.CaptureError(_),
  )
  assert_true(
    failure(() => {
      @tensail.capture([x], xs => {
        if xs[0].item() > 0 {
          [xs[0].square()]
        } else {
          xs
        }
      })
    })
    is @tensail.CaptureError(_),
  )
  assert_true(
    failure(() => {
      @tensail.capture([x], xs => {
        ignore(xs[0].to_array())
        xs
      })
    })
    is @tensail.CaptureError(_),
  )
  assert_true(
    failure(() => {
      @tensail.capture([x], xs => {
        ignore(@tensail.capture(xs, a => a))
        xs
      })
    })
    is @tensail.CaptureError(_),
  )
  assert_true(
    failure(() => @tensail.capture([x], xs => [xs[0].matmul(xs[0])]))
    is @tensail.ShapeError(_),
  )
  let good = @tensail.capture([x], xs => [xs[0].shift(-2)])
  assert_eq(good.run([y])[0].item(), 3.0)
}

///|
test "automatic shape capture guards shape-dependent control flow and cache misses" {
  let calls = []
  let p = @tensail.DynamicPlan::capture([[Symbol("batch"), Fixed(3)]], xs => {
    let n = xs[0].size(0)
    calls.push(n)
    if n == 1 {
      [xs[0].flatten()]
    } else {
      [xs[0].sum(axis=-1)]
    }
  })
  assert_true(failure(() => p.specialize([[1, 3]])) is @tensail.CaptureError(_))
  let input = @tensail.ones([1, 3])
  assert_eq(p.run([input])[0].shape(), [3])
  assert_eq(p.run([input.neg()])[0].to_array(), [-1.0, -1.0, -1.0])
  assert_eq(p.run([@tensail.ones([2, 3])])[0].to_array(), [3.0, 3.0])
  assert_eq(p.specialize([[1, 3]]).output_shapes(), [[3]])
  assert_eq(calls, [1, 2])
  assert_eq(p.stats().misses, 2L)
  assert_eq(p.stats().hits, 2L)
}

///|
test "shape guards do not authorize dtype, stride or tracking branches" {
  let x = @tensail.ones([5])
  assert_true(
    failure(() => {
      @tensail.capture([x], xs => {
        if xs[0].is_contiguous() {
          xs
        } else {
          [xs[0].neg()]
        }
      })
    })
    is @tensail.CaptureError(_),
  )
  assert_true(
    failure(() => {
      @tensail.capture([x], xs => {
        if xs[0].requires_grad() {
          xs
        } else {
          [xs[0].square()]
        }
      })
    })
    is @tensail.CaptureError(_),
  )
  assert_true(
    failure(() => {
      @tensail.capture([x], xs => {
        if xs[0].dtype() == F32 {
          xs
        } else {
          [xs[0].sqrt()]
        }
      })
    })
    is @tensail.CaptureError(_),
  )
  let p = @tensail.capture([x], xs => [xs[0].add(@tensail.scalar(5.0))])
  assert_eq(p.run([x.neg()])[0].to_array(), Array::make(5, 4.0))
}

///|
test "layout-dependent replay preserves explicit copies and no-copy views" {
  let sample = @tensail.ones([2, 3])
  let strided = @tensail.arange(6).reshape([3, 2]).t()
  let p = @tensail.capture([sample], xs => {
    [xs[0].contiguous(), xs[0].reshape([6])]
  })
  let out = p.run([strided])
  assert_true(out[0].is_contiguous())
  assert_eq(out[1].to_array(), strided.to_array())
  assert_eq(p.metal_summary().steps, 0)
  let view = @tensail.capture([sample], xs => [xs[0].view([6])])
  assert_true(failure(() => view.run([strided])) is @tensail.ShapeError(_))
  assert_true(
    failure(() => @tensail.capture([sample], xs => [xs[0].cast(F32)]))
    is @tensail.CaptureError(_),
  )
}

///|
test "captured axis softmax and multiple reductions rebind independently of sample storage" {
  let sample = @tensail.zeros([2, 3, 5], dtype=F16)
  let p = @tensail.capture([sample], xs => {
    [
      xs[0].softmax(axis=1).mean_axes([-1, 0]),
      xs[0].log_softmax(axis=-3).sum_axes([2, 1], keepdim=true),
    ]
  })
  let x = @tensail.arange(30).scale(0.1).reshape([2, 3, 5]).flip(1)
  let first = x.softmax(axis=1).mean_axes([-1, 0])
  let second = x.log_softmax(axis=-3).sum_axes([2, 1], keepdim=true)
  let ys = p.run([x])
  assert_close(ys[0], first.to_array())
  assert_close(ys[1], second.to_array())
  if @tensail.metal_metrics() is Some(_) {
    let gpu = p.metal().run([x.to_metal()])
    assert_close(gpu[0].download(), first.to_array())
    assert_close(gpu[1].download(), second.to_array())
  }
}

///|
test "causal softmax uses rectangular rows, handles empty prefixes and never captures arbitrary masks" {
  let x = @tensail.arange(30).scale(0.25).reshape([2, 5, 3]).t().track()
  let seed = @tensail.randn(x.shape(), rng=@tensail.generator(942UL))
  for diagonal in [-2147483648, -1, 0, 2, 2147483647] {
    let mask = @tensail.causal_mask(3, 5, diagonal~)
    let want = x.masked_softmax(mask)
    let grad = want.backward(seed~).get(x)
    let actual = x.causal_softmax(diagonal~)
    assert_close(actual, want.to_array())
    assert_close(actual.backward(seed~).get(x), grad.to_array())
    let p = @tensail.capture([x], xs => [xs[0].causal_softmax(diagonal~)])
    let joint = p.with_gradients([0], seed=true)
    check_plan_outputs(joint, [x, seed], [want, grad])
  }
  for dtype in [@tensail.F16, BF16, F64] {
    let a = x.cast(dtype)
    let want = a.masked_softmax(@tensail.causal_mask(3, 5))
    assert_close(a.causal_softmax(), want.to_array())
  }
  let bad = @tensail.ones([4])
  assert_true(failure(() => bad.causal_softmax()) is @tensail.ShapeError(_))
  assert_true(
    failure(() => {
      @tensail.capture([x], xs => {
        [xs[0].masked_softmax(@tensail.causal_mask(3, 5))]
      })
    })
    is @tensail.CaptureError(_),
  )
}

///|
test "causal softmax masks invalid logits before normalization and fuses adjacent maps" {
  let x = @tensail.tensor(
    [1, @double.not_a_number, @double.neg_infinity, @double.neg_infinity],
    [2, 2],
  )
  let g = @tensail.Graph()
  let y = g.input(x.shape()).scale(0.5).causal_softmax().shift(1)
  let p = g.compile([y])
  assert_eq(p.metal_summary().steps, 1)
  check_plan_outputs(p, [x], [@tensail.tensor([2, 1, 1, 1], x.shape())])
  for shape in [[2, 0, 7], [2, 3, 0]] {
    let empty = @tensail.Graph()
    let y = empty.input(shape).causal_softmax()
    let t = @tensail.zeros(shape)
    check_plan_outputs(empty.compile([y]), [t], [t])
  }
}

///|
test "captured multi-axis reductions narrow once and snapshot the axis list" {
  let x = @tensail.tensor(
    [40000, 2, -40000, 4, 40000, 6, -40000, 8],
    [2, 2, 2],
    dtype=F16,
  )
  let axes = [0, 1]
  let p = @tensail.capture([x], xs => [xs[0].sum_axes(axes)])
  axes[1] = 2
  assert_eq(p.run([x])[0].to_array(), [0.0, 20.0])
  assert_eq(p.metal_summary().steps, 1)
  let b = @tensail.zeros([2], dtype=F16)
  let add = @tensail.capture([x, b], xs => [xs[0].add(xs[1])])
  let grad = add.with_gradients([1], seed=true).run([x, b, x])[1]
  assert_eq(grad.to_array(), [0.0, 20.0])
}

///|
test "capture uniform constants at the sample precision and rebind their shape" {
  let f = @tensail.DynamicPlan::capture([[Symbol("n"), Fixed(3)]], xs => {
    let x = xs[0]
    let y = x.add(@tensail.full([x.shape()[0], 1], 1.5))
    [y.mul(@tensail.ones([3])), @tensail.zeros(x.shape())]
  })
  for n in [2, 0, 4, 2] {
    let x = @tensail.full([n, 3], 2.0)
    let outputs = f.run([x])
    assert_eq(outputs[0].to_array(), Array::make(n * 3, 3.5))
    assert_eq(outputs[1].shape(), [n, 3])
    assert_eq(outputs[1].to_array(), Array::make(n * 3, 0.0))
    if @tensail.metal_metrics() is Some(_) {
      compare_metal(f.prepare([x]), [x])
    }
  }
  let x = @tensail.zeros([2], dtype=F64)
  let y = @tensail.capture([x], _ => [@tensail.scalar(1.5, dtype=F64)])
  assert_eq(y.run([x])[0].dtype(), F64)
  assert_true(
    failure(() => @tensail.capture([x], _ => [@tensail.scalar(1.5)]))
    is @tensail.CaptureError(_),
  )
}

///|
test "scratch used to assemble an unsupported tensor is never recorded as zeros" {
  let labels = @tensail.indices([0, 1], [2])
  assert_true(
    failure(() => @tensail.capture([], _ => [@tensail.eye(2)]))
    is @tensail.CaptureError(_),
  )
  assert_true(
    failure(() => @tensail.capture([], _ => [labels.one_hot(2)]))
    is @tensail.CaptureError(_),
  )
  assert_true(
    failure(() => {
      @tensail.capture([], _ => [@tensail.full([2], 7, requires_grad=true)])
    })
    is @tensail.CaptureError(_),
  )
}
