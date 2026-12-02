"""Tiny MLP (12 -> 16 -> 8 -> 4) trained with NumPy; post-training and quantisation-aware int-N quantisation;
integer-only inference reference that the C code must match bit for bit."""
from __future__ import annotations
import numpy as np

SIZES = (12, 16, 8, 4)


def init(rng):
    return [(rng.normal(0, np.sqrt(2 / a), (a, b)), np.zeros(b)) for a, b in zip(SIZES[:-1], SIZES[1:])]


def forward(params, X, wq=None):
    h = X
    for i, (W, b) in enumerate(params):
        if wq is not None:
            W = fake_quant(W, wq)
        h = h @ W + b
        if i < len(params) - 1:
            h = np.maximum(h, 0)
    return h


def fake_quant(W, bits):
    qmax = 2 ** (bits - 1) - 1
    s = np.abs(W).max() / qmax + 1e-12
    return np.clip(np.round(W / s), -qmax, qmax) * s


def train(X, y, seed, epochs=300, lr=0.01, wq=None, init_params=None):
    rng = np.random.default_rng(seed)
    params = init_params or init(rng)
    m = [[np.zeros_like(p) for p in layer] for layer in params]
    v = [[np.zeros_like(p) for p in layer] for layer in params]
    t = 0
    Y = np.eye(4)[y]
    for ep in range(epochs):
        idx = rng.permutation(len(y))
        for s in range(0, len(y), 64):
            b = idx[s:s + 64]
            hs, h = [X[b]], X[b]
            Ws = [fake_quant(W, wq) if wq else W for W, _ in params]
            for i, ((_, bb), W) in enumerate(zip(params, Ws)):
                h = h @ W + bb
                if i < len(params) - 1:
                    h = np.maximum(h, 0)
                hs.append(h)
            z = hs[-1] - hs[-1].max(1, keepdims=True)
            p = np.exp(z) / np.exp(z).sum(1, keepdims=True)
            g = (p - Y[b]) / len(b)
            t += 1
            for i in range(len(params) - 1, -1, -1):
                gW, gb = hs[i].T @ g, g.sum(0)          # straight-through estimator for fake-quant weights
                if i > 0:
                    g = (g @ Ws[i].T) * (hs[i] > 0)
                for k, grad in enumerate((gW, gb)):
                    m[i][k] = 0.9 * m[i][k] + 0.1 * grad
                    v[i][k] = 0.999 * v[i][k] + 0.001 * grad ** 2
                    upd = lr * (m[i][k] / (1 - 0.9 ** t)) / (np.sqrt(v[i][k] / (1 - 0.999 ** t)) + 1e-8)
                    params[i][k][...] -= upd
    return params


def standardise_fit(X):
    return X.mean(0), X.std(0) + 1e-9


# ---- integer-only inference -----------------------------------------------------------
def quantise_model(params, Xcal, bits=8, act_bits=8):
    """Symmetric per-tensor weights (`bits`), int8 input/activations calibrated on Xcal.
    Layer i computes acc = sum(Wq * a_q) + bq (int32), then requantises to int8:
    a_out = clamp((acc * M0 + 2^(s-1)) >> s) with M0 an int32 multiplier and shift s (like TFLite)."""
    qa = 2 ** (act_bits - 1) - 1
    h = Xcal
    a_scale = [np.abs(h).max() / qa]
    for i, (W, b) in enumerate(params):
        h = h @ W + b
        if i < len(params) - 1:
            h = np.maximum(h, 0)
        a_scale.append(np.abs(h).max() / qa if i < len(params) - 1 else None)
    layers = []
    for i, (W, b) in enumerate(params):
        qmax = 2 ** (bits - 1) - 1
        sw = np.abs(W).max() / qmax + 1e-12
        Wq = np.clip(np.round(W / sw), -qmax, qmax).astype(np.int8)
        s_in = a_scale[i]
        bq = np.round(b / (s_in * sw)).astype(np.int32)
        if i < len(params) - 1:
            real = s_in * sw / a_scale[i + 1]
            shift = 0
            while real * (1 << shift) < 2 ** 30 and shift < 40:
                shift += 1
            M0 = int(round(real * (1 << shift)))
            layers.append(dict(W=Wq, b=bq, M0=M0, shift=shift, relu=True))
        else:
            layers.append(dict(W=Wq, b=bq, M0=0, shift=0, relu=False))
    return dict(layers=layers, in_scale=a_scale[0], act_bits=act_bits)


def quantise_input(model, x):
    qa = 2 ** (model["act_bits"] - 1) - 1
    return np.clip(np.round(x / model["in_scale"]), -qa, qa).astype(np.int32)


def int_forward(model, xq):
    """Reference integer inference for one sample (xq: int array). Returns int32 logits."""
    a = xq.astype(np.int64)
    qa = 2 ** (model["act_bits"] - 1) - 1
    for L in model["layers"]:
        acc = a @ L["W"].astype(np.int64) + L["b"].astype(np.int64)
        if L["relu"]:
            acc = np.maximum(acc, 0)
            a = np.minimum((acc * L["M0"] + (1 << (L["shift"] - 1))) >> L["shift"], qa)
        else:
            a = acc
    return a


def predict_int(model, X):
    return np.array([int(np.argmax(int_forward(model, quantise_input(model, x)))) for x in X])
