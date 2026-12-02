import numpy as np
import pytest
from tinyml.data import dataset, features, make_window
from tinyml.mlp import (forward, int_forward, predict_int, quantise_input, quantise_model, standardise_fit, train, fake_quant)
from tinyml.codegen import build_host, c_logits, emit_header


@pytest.fixture(scope="module")
def trained():
    Xtr, ytr = dataset(200, 0); Xte, yte = dataset(100, 1)
    mu, sd = standardise_fit(Xtr)
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    return train(Xtr, ytr, 0, epochs=60), Xtr, Xte, yte


def test_data_features_are_finite_and_classes_differ():
    rng = np.random.default_rng(0)
    f = [features(make_window(c, rng)) for c in range(4)]
    assert all(np.isfinite(v).all() and len(v) == 12 for v in f)
    assert len({round(float(v[1]), 1) for v in f}) > 1      # kurtosis differs (impulsive bearing class)


def test_float_model_learns(trained):
    p, _, Xte, yte = trained
    assert (forward(p, Xte).argmax(1) == yte).mean() > 0.93


@pytest.mark.parametrize("bits", [8, 4])
def test_c_inference_is_bit_exact_with_python_integer_reference(trained, bits):
    p, Xtr, Xte, _ = trained
    m = quantise_model(p, Xtr, bits)
    lib, _ = build_host(m)
    for x in Xte[:150]:
        xq = quantise_input(m, x)
        assert (c_logits(lib, xq) == int_forward(m, xq)).all()


def test_int8_accuracy_close_to_float(trained):
    p, Xtr, Xte, yte = trained
    fl = (forward(p, Xte).argmax(1) == yte).mean()
    q8 = (predict_int(quantise_model(p, Xtr, 8), Xte) == yte).mean()
    assert abs(fl - q8) < 0.03


def test_fake_quant_levels_and_range():
    W = np.random.default_rng(0).normal(size=(8, 8))
    for bits in (2, 3, 4, 8):
        q = fake_quant(W, bits)
        assert len(np.unique(q)) <= 2 ** bits - 1 and abs(q).max() <= abs(W).max() * 1.0001


def test_header_contains_expected_symbols(trained):
    h = emit_header(quantise_model(trained[0], trained[1], 8))
    for s in ("N_LAYERS 3", "LAYER_M0", "W0[192]"):
        assert s in h


def test_extreme_inputs_do_not_overflow_int32_accumulator(trained):
    p, Xtr, _, _ = trained
    m = quantise_model(p, Xtr, 8)
    lib, _ = build_host(m)
    for v in (127, -127, 0):
        xq = np.full(12, v)
        assert (c_logits(lib, xq) == int_forward(m, xq)).all()
