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
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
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
