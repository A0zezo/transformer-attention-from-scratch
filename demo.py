"""Does the causal mask actually hide the future, and what does attention cost?"""
import time

import numpy as np

from attn import DecoderBlock, causal_mask, multi_head_attention, scaled_dot_product_attention

rng = np.random.default_rng(0)

print("== causality check")
d_model, heads, seq = 32, 4, 16
block = DecoderBlock(d_model, heads, seed=0)
x = rng.normal(size=(1, seq, d_model))
before, _ = block(x, mask=causal_mask(seq))
x2 = x.copy()
x2[0, -1] += 10.0
after, _ = block(x2, mask=causal_mask(seq))
diff_early = np.abs(before[0, :-1] - after[0, :-1]).max()
diff_last = np.abs(before[0, -1] - after[0, -1]).max()
print(f"  changed the last of {seq} tokens")
print(f"  max change at earlier positions: {diff_early:.1e}")
print(f"  max change at the last position: {diff_last:.3f}")

print()
print("== single-head attention cost against sequence length (d_head=64, batch 1)")
print(f"{'seq len':>8}{'best ms':>10}{'us per token':>14}{'vs previous':>13}")
prev = None
for n in (64, 128, 256, 512, 1024):
    Q = rng.normal(size=(1, n, 64))
    K = rng.normal(size=(1, n, 64))
    V = rng.normal(size=(1, n, 64))
    times = []
    for _ in range(5):
        t0 = time.perf_counter()
        scaled_dot_product_attention(Q, K, V)
        times.append(time.perf_counter() - t0)
    best = min(times)
    ratio = "" if prev is None else f"{best / prev:.2f}x"
    print(f"{n:>8}{best * 1000:>10.2f}{best * 1e6 / n:>14.2f}{ratio:>13}")
    prev = best

print()
print("== heads: same d_model=256, seq=512, batch 1")
x = rng.normal(size=(1, 512, 256))
for h in (1, 4, 8):
    Wq, Wk, Wv, Wo = (rng.normal(0, 0.1, (256, 256)) for _ in range(4))
    t0 = time.perf_counter()
    for _ in range(3):
        multi_head_attention(x, Wq, Wk, Wv, Wo, heads=h)
    ms = (time.perf_counter() - t0) / 3 * 1000
    print(f"  heads={h:<3} {ms:>8.1f} ms per call")

print()
print("== a full decoder block (d_model=128, 4 heads, d_ff=512), seq=256")
block = DecoderBlock(128, 4, seed=1)
xb = rng.normal(size=(1, 256, 128))
t0 = time.perf_counter()
for _ in range(3):
    out, w = block(xb, mask=causal_mask(256))
ms = (time.perf_counter() - t0) / 3 * 1000
print(f"  {ms:.1f} ms per block forward, output {out.shape}, weights {w.shape}")
