///|
test "sequence constructors cover endpoints and empty ranges" {
  assert_eq(@tensail.arange(7, start=1, step=2).to_array(), [1, 3, 5])
  assert_eq(@tensail.arange(-2, start=4, step=-3).to_array(), [4, 1])
  assert_eq(@tensail.arange(-2).to_array(), [])
  assert_true(
    failure(() => @tensail.arange(2, step=0)) is @tensail.InvalidArgument(_),
  )
  assert_true(
    failure(() => @tensail.arange(2147483647, start=-1))
    is @tensail.ShapeError(_),
  )
  assert_eq(@tensail.linspace(2, 3, 0).to_array(), [])
  assert_eq(@tensail.linspace(2, 3, 1).to_array(), [2])
  assert_eq(@tensail.linspace(-1, 1, 5).to_array(), [-1, -0.5, 0, 0.5, 1])
  assert_eq(@tensail.eye(2, cols=3).to_array(), [1, 0, 0, 0, 1, 0])
  let shape = [1, 2]
  let x = @tensail.generate(shape, i => {
    shape[0] = 100
    i.to_double()
  })
  assert_eq(x.shape(), [1, 2])
}

///|
test "seeded streams advance, replay and preserve high seed bits" {
  let a = @tensail.generator(7UL)
  let b = @tensail.generator(7UL)
  let c = @tensail.generator(0x100000007UL)
  let x = @tensail.rand([64], rng=a, low=-1, high=2)
  assert_eq(x.to_array(), @tensail.rand([64], rng=b, low=-1, high=2).to_array())
  assert_true(
    x.to_array() != @tensail.rand([64], rng=c, low=-1, high=2).to_array(),
  )
  assert_true(x.to_array().all(v => v >= -1 && v <= 2))
  let y = @tensail.randn([17], rng=a)
  assert_eq(y.to_array(), @tensail.randn([17], rng=b).to_array())
  assert_true(y.to_array() != @tensail.randn([17], rng=a).to_array())
  assert_true(y.to_array().all(v => v.is_finite()))
  assert_true(
    failure(() => @tensail.randn([1], std=-1)) is @tensail.InvalidArgument(_),
  )
}

///|
test "strided reduction kernels handle partial blocks and offsets" {
  for dtype in [@tensail.F32, F64] {
    for n in [4, 7, 8, 9, 31, 32, 33] {
      let x = @tensail.arange(n * n + 2, dtype~)
        .narrow(0, 1, n * n)
        .reshape([n, n])
      let rows = x.sum(axis=1)
      let cols = x.sum(axis=0)
      assert_eq(rows.to_array(), x.t().sum(axis=0).to_array())
      assert_eq(cols.to_array(), x.t().sum(axis=1).to_array())
      for i in 0..<n {
        assert_eq(rows.at([i]), (n * (2 * i * n + n + 1) / 2).to_double())
        assert_eq(
          cols.at([i]),
          (n * (2 * (i + 1) + (n - 1) * n) / 2).to_double(),
        )
      }
    }
  }
}
