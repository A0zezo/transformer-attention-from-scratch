# transformer-attention-from-scratch

Scaled dot-product attention, multi-head attention, a causal mask, layer norm and a pre-norm
decoder block, in numpy. No framework and no pretrained weights: the point is that every line of
the forward pass is visible, including the mask that stops a decoder from reading the future.

## Layout

```
attn/attention.py        softmax, attention, multi-head split/merge, layer norm, gelu, DecoderBlock
tests/test_attention.py  11 tests, including a hand-computed two-token attention and a causality check
demo.py                  the runs whose output is below
```

## Run it

```
pip install -r requirements.txt
python demo.py
python -m pytest -q
```

## Real output

`python demo.py`:

```
== causality check
  changed the last of 16 tokens
  max change at earlier positions: 0.0e+00
  max change at the last position: 10.000

== single-head attention cost against sequence length (d_head=64, batch 1)
 seq len   best ms  us per token  vs previous
      64      0.04          0.69             
     128      0.26          2.06        6.00x
     256      0.94          3.69        3.59x
     512      3.56          6.95        3.77x
    1024     12.98         12.68        3.65x

== heads: same d_model=256, seq=512, batch 1
  heads=1       10.0 ms per call
  heads=4       19.5 ms per call
  heads=8       30.5 ms per call

== a full decoder block (d_model=128, 4 heads, d_ff=512), seq=256
  14.2 ms per block forward, output (1, 256, 128), weights (1, 4, 256, 256)
```

`python -m pytest -q`:

```
11 passed in 0.06s
```

## What the numbers say

- Causality holds in practice, not just in the mask: adding 10.0 to the last of 16 tokens changes
  earlier positions by exactly 0.0 and the last position by 10.0.
- Attention cost grows quadratically with sequence length. Doubling the sequence multiplies the
  time by 3.6 to 3.8x from 128 tokens upward (64 to 128 shows 6x because the small case is
  dominated by call overhead).
- More heads cost more here: at the same d_model of 256, one head takes 10.0 ms, four take 19.5 ms
  and eight take 30.5 ms. In a fused kernel the work would be about the same; in numpy each head
  is a separate small matmul plus a transpose, so the overhead is real.
- A decoder block with d_model 128 and 4 heads takes 14.2 ms per forward at 256 tokens.

## Limits

- Forward pass only. No backward pass, no training, no tokenizer, no positional encodings, no
  optimizer. This is the arithmetic of attention, not a model.
- The tests check equivalence and shapes rather than agreement with a reference implementation,
  beyond the hand-computed cases.
- Timings are single-machine numpy on float64. A real implementation uses fp16 and fused kernels,
  so the head-count result would not transfer.
- Long sequences would need a chunked or sparse attention; this one materialises the full score
  matrix.
