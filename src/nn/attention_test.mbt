///|
fn check_values(
  t : @tensail.Tensor,
  expected : ArrayView[Double],
) -> Unit raise {
  let tol = if t.dtype() == F64 { 1.0e-12 } else { 2.0e-6 }
  assert_eq(t.numel(), expected.length())
  for i, value in t.to_array() {
    assert_true(
      (value - expected[i]).abs() <= tol * (1.0 + expected[i].abs()),
      msg="at \{i}, got \{value} expected \{expected[i]}",
    )
  }
}

///|
/// Compared with torch.nn.functional.scaled_dot_product_attention on CPU.
test "masked cross-attention broadcasts keys, zeroes empty rows and matches PyTorch VJPs" {
  for dtype in [@tensail.F32, F64] {
    let q = @tensail.tensor(
      [1, 2, -1, 3, 2, 1, 0, 2],
      [2, 2, 2],
      dtype~,
      requires_grad=true,
    )
    let k = @tensail.tensor(
      [0, 1, 2, 1, -1, 0],
      [3, 2],
      dtype~,
      requires_grad=true,
    )
    let v = @tensail.tensor(
      [0, 2, 1, 0, -3, 4],
      [3, 2],
      dtype~,
      requires_grad=true,
    )
    let mask = @tensail.mask(
      [
        true, true, false, false, false, false, true, false, true, true, true, true,
      ],
      [2, 2, 3],
    )
    let y = @nn.scaled_dot_product_attention(q, k, v, mask~)
    assert_eq(y.shape(), [2, 2, 2])
    check_values(y, [
      0.8044296825069569, 0.39114063498608626, 0, 0, -0.3211254043955113, 2.214083602930341,
      0.12065791875322253, 1.3251503553543804,
    ])
    let g = y.backward(
      seed=@tensail.arange(9, start=1, dtype~).reshape(y.shape()),
    )
    check_values(g.get(q), [
      -0.6674631297329147, 0, 0, 0, 0.20276397443933875, 0.20276397443933866, -2.7687741738481533,
      0.034166154863431684,
    ])
    check_values(g.get(k), [
      0.7392595137451347, 3.741499742610701, -0.33373156486645733, -3.470403458444499,
      -0.4055279488786775, -0.2710962841662003,
    ])
    check_values(g.get(v), [
      7.781019228920414, 9.315356019055889, 3.925087601260179, 5.175325557874739,
      1.293893169819407, 1.509318423069371,
    ])
  }
}

///|
test "rectangular causal attention, padding masks and zero source length" {
  let q = @tensail.ones([3, 2])
  let k = @tensail.ones([4, 2])
  let v = @tensail.tensor([1, 2, 9, 100], [4, 1], requires_grad=true)
  let y = @nn.scaled_dot_product_attention(q, k, v, causal=true)
  check_values(y, [1, 1.5, 4])
  let mask = @tensail.mask([false, true, true, true], [4])
  let z = @nn.scaled_dot_product_attention(q, k, v, causal=true, mask~)
  check_values(z, [0, 2, 5.5])
  check_values(z.sum().backward().get(v), [0, 1.5, 0.5, 0])
  let empty = @nn.scaled_dot_product_attention(
    q,
    k.narrow(0, 0, 0),
    v.narrow(0, 0, 0),
    causal=true,
  )
  check_values(empty, [0, 0, 0])
  check_values(empty.sum().backward().get(v), [0, 0, 0, 0])
}

///|
test "multi-head attention preserves causality and differentiates combined projection" {
  let rng = @tensail.generator(812UL)
  let layer = @nn.SelfAttention(8, 2, causal=true, dropout=0.25, rng~)
  let x = @tensail.randn([2, 5, 8], rng~, requires_grad=true)
  let full = layer.forward(x, Eval)
  let prefix = layer.forward(x.narrow(1, 0, 3), Eval)
  check_values(full.narrow(1, 0, 3), prefix.to_array())
  let y = layer.forward(x, Train)
  assert_eq(y.shape(), [2, 5, 8])
  assert_true(y.to_array() != full.to_array())
  let grads = y.square().mean().backward()
  assert_true(grads.get(x).norm_value() > 0)
  assert_eq(layer.parameters().length(), 4)
  for p in layer.parameters() {
    let g = grads.get(p.value())
    assert_true(g.all_finite() && g.norm_value() > 0)
  }
  let g = full.select(1, 1).sum().backward().get(x)
  assert_eq(g.narrow(1, 2, 3).norm_value(), 0)
  assert_eq(layer.forward(@tensail.zeros([2, 0, 8]), Eval).shape(), [2, 0, 8])
}
