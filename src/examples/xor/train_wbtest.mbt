///|
test "XOR learns the nonlinear rule from several initializations" {
  for seed in [7UL, 42UL, 257UL] {
    let (start, loss, predictions) = train(seed)
    assert_true(loss < start && loss < 0.02)
    assert_eq(predictions, [0, 1, 1, 0])
  }
}
