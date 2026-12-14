import numpy as np

from crisismmd.metrics import macro_f1, mcnemar_exact, paired_bootstrap


def test_paired_bootstrap_identical_systems_has_zero_difference():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, 200)
    p = rng.integers(0, 3, 200)
    out = paired_bootstrap(y, [p], [p], n_classes=3, n_resamples=200)
    assert out["diff"] == 0.0
    assert out["ci_low"] == out["ci_high"] == 0.0


def test_paired_bootstrap_detects_a_clearly_better_system():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 400)
    good = np.where(rng.random(400) < 0.9, y, 1 - y)
    bad = np.where(rng.random(400) < 0.6, y, 1 - y)
    out = paired_bootstrap(y, [good, good], [bad, bad], n_classes=2, n_resamples=300)
    assert out["diff"] == macro_f1(y, good, 2) - macro_f1(y, bad, 2)
    assert out["ci_low"] > 0
    assert out["p_value"] < 0.01


def test_mcnemar_counts_disagreements():
    y = np.array([0, 0, 1, 1, 1])
    a = np.array([0, 0, 1, 1, 0])  # wrong on the last example
    b = np.array([1, 0, 1, 0, 1])  # wrong on the first and fourth
    out = mcnemar_exact(y, a, b)
    assert (out["only_a"], out["only_b"]) == (2, 1)
    assert 0 < out["p_value"] <= 1


def test_mcnemar_identical_predictions():
    y = np.array([0, 1, 1])
    assert mcnemar_exact(y, y, y)["p_value"] == 1.0
