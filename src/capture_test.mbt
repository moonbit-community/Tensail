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
