# tulpa-transformer

Transformers in [Tulpa](https://github.com/LoQiseaking69/Tulpa): building blocks, training and
inference on top of `nn::` (Tulpa's built-in tensors with reverse-mode autodiff), plus
safetensors and GGUF interop. Pure Tulpa, no native code.

```tulpa
import "tulpa-transformer" as tf

let text = read_file("corpus.txt")
let tok = tf.CharTokenizer.fit(text)
let model = tf.DecoderLM(vocab: tok.vocab_size(), dim: 48, heads: 4, layers: 2, max_len: 128)
let opt = tf.AdamW(model.params(), lr: 3e-3, weight_decay: 0.01, clip: 1.0)

for step in 0..600 {
    let lr = tf.warmup_cosine_lr(step, 3e-3, 30, 600)
    tf.train_step(model, opt, tf.batches(tok.encode(text), 32, 8), lr)
}
print(tok.decode(tf.generate(model, tok.encode("Love "), max_new: 100, temperature: 0.8, top_k: 8)))
tf.safetensors.save("model.safetensors", model.named())
```

`tulpa run examples/char_lm.rav` trains a 70k-parameter character model on two Shakespeare
sonnets in about 30 seconds on a laptop CPU, saves a checkpoint and samples from it.

## What's in it

| Area | |
|---|---|
| Tokenizers | `Tokenizer` interface (`encode`, `decode`, `vocab_size`); `CharTokenizer.fit(text)` |
| Layers | `Linear`, `Embedding`, `LayerNorm`, `RMSNorm`, `FeedForward` (`gelu`, `relu`, `silu`, `swiglu`) |
| Positions | `SinusoidalPE`, `LearnedPE`, `RoPE` (rotary, applied to queries and keys) |
| Attention | `MultiHeadAttention(dim, heads, rope:)`: self- or cross-attention, additive masks (`causal_mask`, `padding_mask`, `combine`), KV cache |
| Blocks and stacks | `EncoderBlock`, `DecoderBlock` (causal self-attention, optional cross-attention), `Encoder`, `DecoderLM` (decoder-only, optional tied embeddings), `Seq2Seq` (encoder-decoder); pre-norm residuals |
| Training | `AdamW` (decoupled weight decay), `SGD` (momentum, Nesterov), global-norm clipping, `warmup_lr`, `warmup_cosine_lr`, `batches`, `train_step`, `evaluate`, `save_checkpoint` / `load_checkpoint` |
| Inference | `generate(model, prompt, max_new:, temperature:, top_k:, top_p:, greedy:, use_cache:)`, `pick(logits, ...)` |
| Interop | `safetensors.save/load/metadata/shapes/load_into` (reads F32, F64, F16, BF16; writes F32); `gguf.read` (metadata; F32, F16, Q8_0 tensors) and `gguf.write` (F32) |

Every layer has `forward`, `params()` (for optimizers) and `named(prefix)` (for checkpoints and
safetensors), so you can compose your own models from the same parts.

## Tensors and shapes

`nn::` tensors are 2-D float64. A sequence is a T×D tensor; a batch is a list of sequences
(the loss is averaged over them before one backward pass). Multi-head attention slices heads out
of the D columns. Safetensors and GGUF tensors with more than two dimensions fold their leading
dimensions into rows.

## Tests

```sh
tulpa test tests/*_test.rav
```

- `reference_test.rav` checks softmax, LayerNorm, RMSNorm, GELU, cross-entropy, sinusoidal
  positions, RoPE, and multi-head attention (plain, causal, padded, RoPE + causal) against
  values computed independently with NumPy (`tools/reference.py` regenerates them), to 1e-9.
- `model_test.rav`: the KV cache gives the same logits as full recomputation (learned,
  sinusoidal and RoPE positions); causal models ignore future tokens; attention gradients match
  finite differences; padded source tokens don't affect a seq2seq model.
- `training_test.rav`: AdamW's decay is decoupled, SGD momentum and clipping, schedules,
  sampling modes, a tiny model learns a pattern, and safetensors, GGUF and checkpoints round-trip.

Interop was also checked against the reference implementations: files written here load with
Hugging Face's `safetensors` and `gguf-py`, and files written by those load here.

## Limits

- CPU only, float64, interpreted: right for learning, testing and small models (up to a few
  hundred thousand parameters train comfortably), not for production LLMs.
- GGUF files are read whole into memory; quantized types beyond Q8_0 (Q4_K and the other k-quants)
  aren't decoded yet.

## Capabilities

`fs`: reading and writing weights, checkpoints and corpora.

## License

Apache-2.0. © 2026 LoQiseaking69. The example corpus is Shakespeare's Sonnets 18 and 116
(public domain).
