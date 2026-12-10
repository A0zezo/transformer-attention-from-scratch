import numpy as np
import pytest

from attn import (DecoderBlock, causal_mask, layer_norm, multi_head_attention,
                  scaled_dot_product_attention, softmax)


def test_softmax_rows_sum_to_one_and_are_shift_invariant():
    x = np.array([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]])
    p = softmax(x)
    assert np.allclose(p.sum(axis=1), 1.0)
    assert np.allclose(softmax(x + 100.0), p)


def test_attention_weights_are_a_distribution_over_keys():
    rng = np.random.default_rng(0)
    Q, K, V = rng.normal(size=(2, 4, 8)), rng.normal(size=(2, 6, 8)), rng.normal(size=(2, 6, 8))
    out, w = scaled_dot_product_attention(Q, K, V)
    assert out.shape == (2, 4, 8)
    assert w.shape == (2, 4, 6)
    assert np.allclose(w.sum(axis=-1), 1.0)


def test_attention_with_one_key_is_a_copy_of_that_value():
    Q = np.array([[[1.0, 0.0]]])
    K = np.array([[[0.0, 1.0]]])
    V = np.array([[[7.0, -3.0]]])
    out, w = scaled_dot_product_attention(Q, K, V)
    assert np.allclose(w, 1.0)
    assert np.allclose(out, V)


def test_hand_computed_two_token_attention():
    Q = np.array([[[1.0, 0.0], [0.0, 1.0]]])
    K = np.array([[[1.0, 0.0], [0.0, 1.0]]])
    V = np.array([[[1.0, 2.0], [3.0, 4.0]]])
    out, w = scaled_dot_product_attention(Q, K, V)
    s = 1.0 / np.sqrt(2.0)
    w0 = np.exp([s, 0.0]); w0 = w0 / w0.sum()
    assert np.allclose(w[0, 0], w0)
    assert np.allclose(out[0, 0], w0[0] * V[0, 0] + w0[1] * V[0, 1])


def test_causal_mask_shape_and_contents():
    m = causal_mask(4)
    assert m.shape == (4, 4)
    assert m[0].tolist() == [True, False, False, False]
    assert m[3].tolist() == [True, True, True, True]
    # decoding: one query against a four-token cache may see everything
    m2 = causal_mask(4, 1)
    assert m2.shape == (1, 4) and m2.all()


def test_causal_masking_hides_future_tokens():
    rng = np.random.default_rng(1)
    d_model, heads, seq = 16, 4, 8
    block = DecoderBlock(d_model, heads, seed=0)
    x = rng.normal(size=(1, seq, d_model))
    out_a, _ = block(x, mask=causal_mask(seq))
    x2 = x.copy()
    x2[0, -1] += 5.0                       # change only the last token
    out_b, _ = block(x2, mask=causal_mask(seq))
    # positions before the change must be untouched
    assert np.allclose(out_a[0, :-1], out_b[0, :-1])
    # and the last position must actually move
    assert not np.allclose(out_a[0, -1], out_b[0, -1])


def test_one_head_with_identity_projections_matches_single_head_attention():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(1, 5, 6))
    eye = np.eye(6)
    out_mh, _ = multi_head_attention(x, eye, eye, eye, eye, heads=1)
    out_sh, _ = scaled_dot_product_attention(x, x, x)
    assert np.allclose(out_mh, out_sh)


def test_multi_head_output_is_not_a_single_head_in_disguise():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(1, 5, 8))
    Wq, Wk, Wv, Wo = (rng.normal(0, 0.3, (8, 8)) for _ in range(4))
    one, _ = multi_head_attention(x, Wq, Wk, Wv, Wo, heads=1)
    two, _ = multi_head_attention(x, Wq, Wk, Wv, Wo, heads=2)
    assert one.shape == two.shape == (1, 5, 8)
    assert not np.allclose(one, two)


def test_layer_norm_output_is_standardised():
    rng = np.random.default_rng(4)
    x = rng.normal(5.0, 3.0, size=(3, 7))
    y = layer_norm(x, np.ones(7), np.zeros(7))
    assert np.allclose(y.mean(axis=-1), 0.0, atol=1e-6)
    assert np.allclose(y.var(axis=-1), 1.0, atol=1e-3)


def test_decoder_block_preserves_shape_and_attention_weights():
    rng = np.random.default_rng(5)
    block = DecoderBlock(d_model=16, heads=4, seed=1)
    x = rng.normal(size=(2, 6, 16))
    out, w = block(x, mask=causal_mask(6))
    assert out.shape == (2, 6, 16)
    assert w.shape == (2, 4, 6, 6)
    assert np.allclose(w.sum(axis=-1), 1.0)


def test_shape_validation():
    with pytest.raises(ValueError):
        DecoderBlock(d_model=10, heads=4)
    with pytest.raises(ValueError):
        scaled_dot_product_attention(np.zeros((1, 2, 4)), np.zeros((1, 3, 5)), np.zeros((1, 3, 5)))
    with pytest.raises(ValueError):
        causal_mask(3, 5)
