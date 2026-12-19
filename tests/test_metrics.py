import numpy as np
import pytest

from sklearn.metrics import f1_score

from crisismmd.metrics import (
    apply_temperature,
    brier_score,
    expected_calibration_error,
    fit_temperature,
    holm,
    macro_f1,
    mcnemar_exact,
    negative_log_likelihood,
    paired_bootstrap,
)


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


def _calibrated_sample(n, rng):
    """Binary predictions whose confidence equals their probability of being right."""
    conf = rng.uniform(0.5, 1.0, n)
    pred = rng.integers(0, 2, n)
    y = np.where(rng.random(n) < conf, pred, 1 - pred)
    probs = np.where(pred[:, None] == np.arange(2), conf[:, None], 1 - conf[:, None])
    return probs, y


def test_ece_is_small_for_calibrated_and_large_for_overconfident_predictions():
    rng = np.random.default_rng(0)
    probs, y = _calibrated_sample(20000, rng)
    assert expected_calibration_error(probs, y) < 0.02
    sharp = apply_temperature(probs, 0.3)  # same ranking, more extreme probabilities
    assert expected_calibration_error(sharp, y) > 0.1


def test_temperature_scaling_recovers_and_repairs_overconfidence():
    rng = np.random.default_rng(1)
    probs, y = _calibrated_sample(20000, rng)
    sharp = apply_temperature(probs, 0.5)
    t = fit_temperature(sharp, y)
    assert t == pytest.approx(2.0, rel=0.1)
    fixed = apply_temperature(sharp, t)
    assert expected_calibration_error(fixed, y) < expected_calibration_error(sharp, y)
    assert negative_log_likelihood(fixed, y) < negative_log_likelihood(sharp, y)


def test_apply_temperature_one_is_identity_and_keeps_argmax():
    probs = np.array([[0.7, 0.2, 0.1], [0.1, 0.1, 0.8]])
    assert np.allclose(apply_temperature(probs, 1.0), probs)
    assert (apply_temperature(probs, 3.0).argmax(1) == probs.argmax(1)).all()


def test_brier_score():
    assert brier_score(np.array([[1.0, 0.0]]), np.array([0])) == 0.0
    assert brier_score(np.array([[0.5, 0.5]]), np.array([1])) == pytest.approx(0.5)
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


def test_holm_correction():
    # thresholds for four tests: 0.0125, 0.0167, 0.025, 0.05; stops at the first failure
    assert holm(np.array([0.01, 0.04, 0.03, 0.005])).tolist() == [True, False, False, True]
    assert holm(np.array([0.001, 0.001])).all()
    assert not holm(np.array([0.2, 0.04])).any()
