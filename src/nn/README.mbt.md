# Neural network layers

Import `"ZSeanYves/tensail"` and `"ZSeanYves/tensail/nn"`.
A `Module` takes one tensor and an explicit mode. Build a custom network
by calling layers from your own function. Use `Sequential` to chain
single-input layers. Shared parameters occur once in its parameter list.

## A classifier

Linear weights have shape `[out, in]`. Extra leading dimensions pass through.
Classes are on the final axis. Use `cross_entropy` for integer targets with
that axis removed. Use `cross_entropy_probs` for dense target probabilities
of the same shape as the logits. Both losses take logits directly.
For integer labels on Metal use `optimizer.metal_indexed`, as in the
[training example](../optim/README.mbt.md#resident-metal-training).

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
Deterministic causal attention can be captured without a separate mask.
For rectangular scores, `scores.causal_softmax()` aligns the first query
with the first key. If the queries are the final positions of a longer
sequence, use `scores.causal_softmax(diagonal=keys-queries)`.

```mbt check
///|
test "a sequence with one padding token" {
  let rng = @tensail.generator(88UL)
  let table = @nn.Embedding(10, 8, padding_idx=0, rng~)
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

`padding_idx` initializes one row to zero and omits its lookup gradient.
A subsequent assignment to that row is visible to reads. Optimizer rules
such as weight decay still apply to the whole table. Negative padding
indices count from the end. Pass `scale_grad_by_freq=true` to average each
row's gradient over its occurrences. The gradient remains dense.

## Capture a module

`compile` fixes the mode and parameter order. It defaults to `Eval`.
Each shape is captured when first seen by `prepare` or `forward`.
Parameters stay live across updates. Tied leaves are reused and the
cached plan never contains their values.

```mbt check
///|
test "compile deterministic layers with a dynamic batch" {
  let net = @nn.Sequential([
    @nn.Linear(4, 8, rng=@tensail.generator(5UL)),
    @nn.SiLU,
    @nn.LayerNorm([8]),
  ])
  let model = @nn.compile(net, [Symbol("batch"), Fixed(4)], autocast=BF16)
  let x = @tensail.ones([3, 4])
  let y = model.forward(x)
  assert_eq(y.shape(), [3, 8])
  assert_false(y.requires_grad())
  if @tensail.metal_metrics() is Some(_) {
    let device = model.forward_metal(x.to_metal())
    assert_eq(device.shape(), y.shape())
  }
  assert_eq(model.stats().misses, 1L)
}
```

Use `mode=Train` for eager gradients through the compiled host plan.
A fixed snapshot from `prepare(x)` consumes the data followed by parameters
in `net.parameters()` order. For a training VJP use `with_gradients` on
the snapshot or capture a loss function. Active dropout uses the explicit
`key=` argument of `forward` or the training session. Eager training still
uses the layer's generator. Capture accepts NCHW 2D convolutions, transposed
convolutions, average and max pooling. Use `capture_indexed` with the
table's weight as a floating input for embedding functions. Arbitrary
attention masks remain eager.

`forward_metal` is for evaluation on prepared shapes. On a compatible
plugin, eligible weights upload directly in the requested compact format.
Repeated calls reuse the immutable copies until a parameter changes,
the required input format changes or `clear_cache()` is called.

For training on Metal, [capture the entire scalar objective](../optim/README.mbt.md#resident-metal-training)
with `optimizer.metal` and call `model.forward(input, Train)` inside the
closure. This includes gradient generation and optimizer updates in the
same device program.
