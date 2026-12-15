import numpy as np
import pytest

from sklearn.metrics import f1_score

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


def test_macro_f1_labels_restricts_the_average():
    # class 2 never occurs, so averaging over all classes adds a zero
    y = np.array([0, 0, 1, 1])
    p = np.array([0, 0, 1, 1])
    assert macro_f1(y, p, 3) == pytest.approx(2 / 3)
    assert macro_f1(y, p, 3, labels=[0, 1]) == 1.0


def test_paired_bootstrap_passes_labels_through():
    y = np.array([0, 0, 1, 1] * 25)
    out = paired_bootstrap(y, [y], [np.zeros_like(y)], n_classes=3, n_resamples=50, labels=[0, 1])
    assert out["diff"] == pytest.approx(1.0 - macro_f1(y, np.zeros_like(y), 3, labels=[0, 1]))


@pytest.mark.parametrize("n_classes", [2, 5])
def test_macro_f1_matches_sklearn(n_classes):
    rng = np.random.default_rng(n_classes)
    for _ in range(20):
        y = rng.integers(0, n_classes, 50)
        p = rng.integers(0, n_classes - 1, 50)  # the last class is never predicted
        expected = f1_score(y, p, labels=list(range(n_classes)), average="macro", zero_division=0)
        assert macro_f1(y, p, n_classes) == pytest.approx(expected)
        present = sorted(set(y))
        expected = f1_score(y, p, labels=present, average="macro", zero_division=0)
        assert macro_f1(y, p, n_classes, labels=present) == pytest.approx(expected)
