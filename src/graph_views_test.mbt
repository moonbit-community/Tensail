///|
test "planned permutations and strided slices preserve values and inverse maps" {
  let graph = @tensail.Graph()
  let x = graph.input([2, 5, 4])
  let order = [1, -1, 0]
  let y = x.permute(order).slice(0, -4, 5, step=2).transpose(1, -1)
  order[0] = 0
  let z = x.slice(1, 2, 2)
  let h = x.slice(-1, 2, 4, step=2147483647)
  let loss = y.square().sum().add(z.sum()).add(h.sum())
  let dx = graph.gradients(loss, [x])[0]
  let p = graph.compile([y, z, loss, dx])
  let a = @tensail.arange(40).reshape([2, 5, 4]).flip(-1).track()
  let direct = a.transpose(0, 1).slice(0, 1, 5, step=2)
  let want = direct.square().sum().add(a.narrow(2, 2, 1).sum())
  let values = p.run([a])
  assert_eq(values[0].to_array(), direct.to_array())
  assert_eq(values[1].shape(), [2, 0, 4])
  assert_eq(values[2].item(), want.item())
  assert_eq(values[3].to_array(), want.backward().get(a).to_array())
  assert_eq(values[2].backward().get(a).to_array(), values[3].to_array())
  if @tensail.metal_metrics() is Some(_) {
    for fuse in [false, true] {
      let gpu = p.metal(fuse~).run([a.detach().to_metal()])
      for i, value in values {
        assert_eq(gpu[i].download().to_array(), value.to_array())
      }
    }
  }
}

///|
test "consecutive permutations cancel and transposed products use a single step" {
  let g = @tensail.Graph()
  let x = g.input([3, 5])
  let w = g.input([4, 5])
  let x2 = x.t().t()
  let y = x2.matmul(w.t())
  let p = g.compile([x2, y])
  assert_eq(p.metal_summary().steps, 1)
  let a = @tensail.arange(15).reshape([3, 5])
  let b = @tensail.arange(20).reshape([4, 5])
  let out = p.run([a, b])
  assert_true(out[0].shares_storage(a))
  assert_eq(out[1].to_array(), a.matmul(b.t()).to_array())
  assert_true(failure(() => x.permute([1, -1])) is @tensail.ShapeError(_))
  assert_true(failure(() => x.slice(-1, 4, 6)) is @tensail.IndexError(_))
}
