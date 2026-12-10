"""Self-attention and a decoder block in numpy, written out rather than imported.

Everything is batched over the leading axis: inputs are (batch, seq, d_model).
"""
from __future__ import annotations

import numpy as np


def softmax(x, axis=-1):
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


def causal_mask(n_keys: int, n_queries: int | None = None) -> np.ndarray:
    """True where a query may attend: key index <= query index.

    With n_queries < n_keys the queries are the last n_queries positions, which is
    the decoding case (one new token against a longer cache).
    """
    n_queries = n_keys if n_queries is None else n_queries
    if n_queries > n_keys:
        raise ValueError("cannot have more queries than keys")
    q = np.arange(n_keys - n_queries, n_keys)[:, None]
    k = np.arange(n_keys)[None, :]
    return k <= q


def scaled_dot_product_attention(Q, K, V, mask=None):
    """Attention(Q, K, V) = softmax(QK^T / sqrt(d)) V.

    Q: (batch, n_queries, d), K/V: (batch, n_keys, d). Returns (output, weights).
    """
    d = Q.shape[-1]
    if K.shape[-1] != d or V.shape[-1] != d:
        raise ValueError("Q, K and V must share the head dimension")
    scores = Q @ K.swapaxes(-1, -2) / np.sqrt(d)
    if mask is not None:
        if mask.shape[-2:] != scores.shape[-2:]:
            raise ValueError(f"mask shape {mask.shape} does not match scores {scores.shape}")
        scores = np.where(mask, scores, -np.inf)
    weights = softmax(scores, axis=-1)
    return weights @ V, weights


def _split_heads(x, heads):
    batch, seq, d_model = x.shape
    if d_model % heads:
        raise ValueError("d_model must be divisible by heads")
    return x.reshape(batch, seq, heads, d_model // heads).transpose(0, 2, 1, 3)


def _merge_heads(x):
    batch, heads, seq, head_dim = x.shape
    return x.transpose(0, 2, 1, 3).reshape(batch, seq, heads * head_dim)


def multi_head_attention(x, Wq, Wk, Wv, Wo, heads: int, mask=None):
    """x: (batch, seq, d_model). Weight matrices are (d_model, d_model)."""
    batch, seq, d_model = x.shape
    q = _split_heads(x @ Wq, heads)
    k = _split_heads(x @ Wk, heads)
    v = _split_heads(x @ Wv, heads)
    out, weights = scaled_dot_product_attention(q, k, v, mask=mask)
    return _merge_heads(out) @ Wo, weights


def layer_norm(x, gamma, beta, eps: float = 1e-5):
    mu = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    return gamma * (x - mu) / np.sqrt(var + eps) + beta


def gelu(x):
    return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * x ** 3)))


class DecoderBlock:
    """Pre-norm block: x + attn(ln(x)), then x + ffn(ln(x))."""

    def __init__(self, d_model: int, heads: int, d_ff: int | None = None, seed: int = 0):
        if d_model % heads:
            raise ValueError("d_model must be divisible by heads")
        rng = np.random.default_rng(seed)
        d_ff = d_ff or 4 * d_model
        scale = 1.0 / np.sqrt(d_model)
        self.heads = heads
        self.Wq = rng.normal(0, scale, (d_model, d_model))
        self.Wk = rng.normal(0, scale, (d_model, d_model))
        self.Wv = rng.normal(0, scale, (d_model, d_model))
        self.Wo = rng.normal(0, scale, (d_model, d_model))
        self.g1, self.b1 = np.ones(d_model), np.zeros(d_model)
        self.g2, self.b2 = np.ones(d_model), np.zeros(d_model)
        self.W1 = rng.normal(0, scale, (d_model, d_ff))
        self.b1f = np.zeros(d_ff)
        self.W2 = rng.normal(0, scale, (d_ff, d_model))
        self.b2f = np.zeros(d_model)

    def __call__(self, x, mask=None):
        h = layer_norm(x, self.g1, self.b1)
        attn_out, weights = multi_head_attention(h, self.Wq, self.Wk, self.Wv, self.Wo,
                                                 self.heads, mask=mask)
        x = x + attn_out
        h = layer_norm(x, self.g2, self.b2)
        ffn = gelu(h @ self.W1 + self.b1f) @ self.W2 + self.b2f
        return x + ffn, weights
