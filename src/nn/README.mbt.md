# Neural network layers

Import `"ZSeanYves/tensail"` and `"ZSeanYves/tensail/nn"`.
A `Module` takes one tensor and an explicit mode. Build a custom network
by calling layers from your own function. Use `Sequential` to chain
single-input layers. Shared parameters occur once in its parameter list.

## A classifier

Linear weights have shape `[out, in]`. Extra leading dimensions pass through.
Classification losses take classes on the final axis and integer targets
with that axis removed. Feed logits directly to `cross_entropy`.

```mbt check
///|
test "one gradient per parameter" {
  let rng = @tensail.generator(42UL)
  let model = @nn.Sequential([
    @nn.Linear(4, 8, rng~),
    @nn.ReLU,
    @nn.Dropout(0.1, rng~),
    @nn.Linear(8, 2, rng~),
  ])
  let x = @tensail.randn([3, 4], rng~)
  let labels = @tensail.indices([1, 0, 1], [3])
  let loss = @nn.cross_entropy(model.forward(x, Train), labels)
  let grads = loss.backward()
  for p in model.parameters() {
    assert_true(grads.get(p.value()).all_finite())
  }
  let logits = model.forward(x, Eval)
  assert_false(logits.requires_grad())
  assert_eq(logits.argmax(axis=-1).shape(), [3])
}
```

`Train` reads tracked parameters and enables dropout. `Eval` detaches the
parameters and disables dropout. An input explicitly tracked by the caller
can still be differentiated in `Eval`. Use an untracked input for inference.

## Causal attention

Use batch-first `[batch, tokens, width]` inputs for `SelfAttention`.
A key mask broadcasts to `[batch, heads, queries, keys]`. True means allowed.
The functional `scaled_dot_product_attention` also accepts separate query,
key and value tensors. Its arguments already have a head axis when needed.

```mbt check
///|
test "a sequence with one padding token" {
  let rng = @tensail.generator(88UL)
  let table = @nn.Embedding(10, 8, rng~)
  let layer = @nn.SelfAttention(8, 2, causal=true, rng~)
  let tokens = @tensail.indices([3, 7, 0], [1, 3])
  let mask = @tensail.mask([true, true, false], [1, 1, 1, 3])
  let x = table.forward(tokens, Train)
  let y = layer.attend(x, Train, mask~)
  assert_eq(y.shape(), [1, 3, 8])
  let grads = y.square().mean().backward()
  assert_true(grads.get(table.weight.value()).all_finite())
}
```

A key mask suppresses attention **to** padded positions. Mask padded query
positions separately in your objective. The attention core produces zeros
for an empty set of keys. An output projection may still add bias.
