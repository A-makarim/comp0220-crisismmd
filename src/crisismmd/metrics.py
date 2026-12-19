"""Classification metrics used throughout the report."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)


def macro_f1(y_true, y_pred, n_classes: int, labels=None) -> float:
    """Macro-F1 over *all* classes, including any class absent from the predictions.

    ``labels`` restricts the average to a subset of classes, e.g. the classes that occur in a
    subgroup of the test set (otherwise a class absent from the subgroup counts as F1 = 0).
    """
    # Computed from the confusion matrix with numpy: identical to sklearn's f1_score
    # (average="macro", zero_division=0) but fast enough for thousands of bootstrap resamples.
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    cm = np.bincount(y_true * n_classes + y_pred, minlength=n_classes * n_classes).reshape(n_classes, n_classes)
    tp = np.diag(cm)
    denom = cm.sum(axis=0) + cm.sum(axis=1)  # 2*tp + fp + fn
    f1 = np.divide(2 * tp, denom, out=np.zeros(n_classes), where=denom > 0)
    labels = list(range(n_classes)) if labels is None else list(labels)
    return float(f1[labels].mean())


def classification_report(y_true, y_pred, classes: tuple[str, ...]) -> dict:
    labels = list(range(len(classes)))
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, average=None, zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)),
        "per_class": {
            c: {
                "precision": float(p[i]),
                "recall": float(r[i]),
                "f1": float(f[i]),
                "support": int(s[i]),
                "correct": int(((y_true == i) & (y_pred == i)).sum()),
            }
            for i, c in enumerate(classes)
        },
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def paired_bootstrap(
    y_true, preds_a, preds_b, n_classes: int, n_resamples: int = 2000, seed: int = 0, labels=None
) -> dict:
    """Paired bootstrap of the macro-F1 difference between two systems (A minus B).

    ``preds_a`` and ``preds_b`` are lists of prediction arrays, one per training seed, aligned
    with ``y_true``. Each resample draws one set of test indices and applies it to every seed,
    so the statistic is the seed-averaged difference on the same resampled test set.
    ``labels`` is passed on to :func:`macro_f1`.
    """
    y_true = np.asarray(y_true)
    preds_a = [np.asarray(p) for p in preds_a]
    preds_b = [np.asarray(p) for p in preds_b]

    def diff(idx):
        fa = np.mean([macro_f1(y_true[idx], p[idx], n_classes, labels) for p in preds_a])
        fb = np.mean([macro_f1(y_true[idx], p[idx], n_classes, labels) for p in preds_b])
        return fa - fb

    n = len(y_true)
    rng = np.random.default_rng(seed)
    observed = diff(np.arange(n))
    samples = np.array([diff(rng.integers(0, n, n)) for _ in range(n_resamples)])
    low, high = np.percentile(samples, [2.5, 97.5])
    # two-sided p-value: how often the resampled difference falls on the other side of zero
    p = 2 * min((samples <= 0).mean(), (samples >= 0).mean())
    return {"diff": float(observed), "ci_low": float(low), "ci_high": float(high), "p_value": float(min(p, 1.0))}


def holm(p_values: np.ndarray, alpha: float = 0.05) -> np.ndarray:
    """Which p-values stay significant after Holm's correction for the number of comparisons."""
    order = np.argsort(p_values)
    passed = p_values[order] <= alpha / np.arange(len(p_values), 0, -1)
    keep = np.zeros(len(p_values), dtype=bool)
    keep[order[: len(passed) if passed.all() else int(np.argmin(passed))]] = True
    return keep


def mcnemar_exact(y_true, pred_a, pred_b) -> dict:
    """Exact (binomial) McNemar test on per-example correctness of two systems."""
    from scipy.stats import binomtest

    y_true = np.asarray(y_true)
    correct_a = np.asarray(pred_a) == y_true
    correct_b = np.asarray(pred_b) == y_true
    only_a = int((correct_a & ~correct_b).sum())
    only_b = int((~correct_a & correct_b).sum())
    p = 1.0 if only_a + only_b == 0 else binomtest(only_a, only_a + only_b, 0.5).pvalue
    return {"only_a": only_a, "only_b": only_b, "p_value": float(p)}


def reliability_bins(probs, y_true, n_bins: int = 15) -> dict:
    """Top-label confidence and accuracy in equal-width confidence bins (empty bins are NaN)."""
    probs = np.asarray(probs, dtype=float)
    confidence = probs.max(axis=1)
    correct = probs.argmax(axis=1) == np.asarray(y_true)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    which = np.clip(np.digitize(confidence, edges[1:-1], right=True), 0, n_bins - 1)
    count = np.bincount(which, minlength=n_bins)
    with np.errstate(invalid="ignore"):
        conf = np.bincount(which, weights=confidence, minlength=n_bins) / count
        acc = np.bincount(which, weights=correct, minlength=n_bins) / count
    return {"edges": edges, "confidence": conf, "accuracy": acc, "count": count}


def expected_calibration_error(probs, y_true, n_bins: int = 15) -> float:
    """Top-label ECE: bin-size-weighted mean of |accuracy - confidence| (Guo et al., 2017)."""
    bins = reliability_bins(probs, y_true, n_bins)
    used = bins["count"] > 0
    gap = np.abs(bins["accuracy"][used] - bins["confidence"][used])
    return float((gap * bins["count"][used]).sum() / bins["count"].sum())


def negative_log_likelihood(probs, y_true, eps: float = 1e-12) -> float:
    probs = np.asarray(probs, dtype=float)
    return float(-np.log(np.clip(probs[np.arange(len(probs)), np.asarray(y_true)], eps, 1.0)).mean())


def brier_score(probs, y_true) -> float:
    """Mean squared distance between the probability vector and the one-hot label."""
    probs = np.asarray(probs, dtype=float)
    onehot = np.eye(probs.shape[1])[np.asarray(y_true)]
    return float(((probs - onehot) ** 2).sum(axis=1).mean())


def apply_temperature(probs, temperature: float, eps: float = 1e-12) -> np.ndarray:
    """Rescale probabilities as softmax(log p / T); log p equals the logits up to a constant."""
    logits = np.log(np.clip(np.asarray(probs, dtype=float), eps, 1.0)) / temperature
    logits -= logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    return exp / exp.sum(axis=1, keepdims=True)


def fit_temperature(probs, y_true, bounds: tuple[float, float] = (0.05, 20.0)) -> float:
    """Temperature that minimises the NLL of ``probs`` (fit it on validation data only)."""
    from scipy.optimize import minimize_scalar

    res = minimize_scalar(
        lambda log_t: negative_log_likelihood(apply_temperature(probs, np.exp(log_t)), y_true),
        bounds=(np.log(bounds[0]), np.log(bounds[1])), method="bounded",
    )
    return float(np.exp(res.x))
