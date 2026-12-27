///|
test "seeded weighted sampling, zero-mass categories and huge weights" {
  let weights = @tensail.tensor(
    [0, 0, 5, 1, 0, 0, 1.0e308, 1.0e308, 1.0e308],
    [3, 3],
    dtype=F64,
  )
  let samples = weights.multinomial(2048, rng=@tensail.generator(654UL))
  let same = weights
    .t()
    .contiguous()
    .t()
    .multinomial(2048, rng=@tensail.generator(654UL))
  assert_eq(samples.shape(), [3, 2048])
  assert_eq(samples.to_array(), same.to_array())
  let counts = samples.one_hot(3).sum(axis=1)
  assert_eq(counts.select(0, 0).to_array(), [0, 0, 2048])
  assert_eq(counts.select(0, 1).to_array(), [2048, 0, 0])
  for n in counts.select(0, 2).to_array() {
    assert_true(n > 552 && n < 818)
  }
  let invalid = @tensail.indices([-1], [])
  assert_true(failure(() => invalid.one_hot(3)) is @tensail.IndexError(_))
  assert_true(
    failure(() => @tensail.zeros([3, 1]).multinomial(1))
    is @tensail.InvalidArgument(_),
  )
  assert_true(
    failure(() => weights.neg().multinomial(2)) is @tensail.InvalidArgument(_),
  )
  assert_true(
    failure(() => weights.multinomial(0)) is @tensail.InvalidArgument(_),
  )
  assert_eq(@tensail.zeros([0, 3]).multinomial(2).shape(), [0, 2])
}
