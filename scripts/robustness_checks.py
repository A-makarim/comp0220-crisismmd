"""Checks on the main conclusions, from the saved predictions (no training).

1. Class weighting: how much of the Part B gain is left without the rarest class?
2. Fusion against simpler ways of using both modalities: averaging the probabilities of
   the text and image models, and using the better one per event (chosen on validation).
3. Near-duplicate images between the training and test splits.

Writes results/tables/robustness.csv.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from crisismmd.data import get_task, load_split  # noqa: E402
from crisismmd.features import load_feature_cache  # noqa: E402
from crisismmd.metrics import macro_f1, paired_bootstrap  # noqa: E402
from crisismmd.paths import PREDICTIONS_DIR, TABLES_DIR  # noqa: E402

SEEDS = (0, 1, 2)
RARE = "affected_individuals"
DUPLICATE_COSINE = 0.99


def load_probs(task_key: str, config: str, split: str) -> list[np.ndarray]:
    """Class probabilities per seed, in the order of the official split."""
    classes = get_task(task_key).classes
    order = load_split(task_key, split)["image_id"].to_numpy()
    out = []
    for seed in SEEDS:
        (path,) = PREDICTIONS_DIR.glob(f"R*-{task_key}-{config}-s{seed}_test.csv")
        df = pd.read_csv(path.with_name(path.name.replace("_test", f"_{split}")), dtype={"image_id": str})
        if not np.array_equal(df["image_id"].to_numpy(), order):
            raise ValueError(f"row order of {path.name} differs from the {split} split")
        out.append(df[[f"p_{c}" for c in classes]].to_numpy())
    return out


def labels(probs: list[np.ndarray]) -> list[np.ndarray]:
    return [p.argmax(1) for p in probs]


def better_modality_per_event(task_key: str) -> list[np.ndarray]:
    """Use the text or image prediction of each event, whichever has the higher validation macro-F1."""
    n = len(get_task(task_key).classes)
    dev, test = load_split(task_key, "dev"), load_split(task_key, "test")
    preds = {(m, s): labels(load_probs(task_key, m, s)) for m in ("text_cnn", "image_mlp") for s in ("dev", "test")}
    out = []
    for k in range(len(SEEDS)):
        chosen = preds["text_cnn", "test"][k].copy()
        for event in test["event_name"].unique():
            in_dev, in_test = (dev["event_name"] == event).to_numpy(), (test["event_name"] == event).to_numpy()
            score = {m: macro_f1(dev["y"].to_numpy()[in_dev], preds[m, "dev"][k][in_dev], n)
                     for m in ("text_cnn", "image_mlp")}
            if score["image_mlp"] > score["text_cnn"]:
                chosen[in_test] = preds["image_mlp", "test"][k][in_test]
        out.append(chosen)
    return out


def main() -> None:
    rows = []

    def add(check: str, task: str, value: float, low=np.nan, high=np.nan) -> None:
        rows.append({"check": check, "task": task, "value": value, "ci95_low": low, "ci95_high": high})

    def add_gap(check: str, task: str, y, a, b, n: int, classes=None) -> None:
        boot = paired_bootstrap(y, a, b, n, labels=classes)
        add(check, task, boot["diff"], boot["ci_low"], boot["ci_high"])

    classes = get_task("B").classes
    y = load_split("B", "test")["y"].to_numpy()
    weighted, plain = (labels(load_probs("B", c, "test")) for c in ("fusion_cnn_weighted", "fusion_cnn"))
    add_gap("weighting gain, all classes", "B", y, weighted, plain, len(classes))
    add_gap(f"weighting gain without {RARE}", "B", y, weighted, plain, len(classes),
            [i for i, c in enumerate(classes) if c != RARE])

    for task in ("A", "B"):
        n = len(get_task(task).classes)
        y = load_split(task, "test")["y"].to_numpy()
        fusion = labels(load_probs(task, "fusion_cnn", "test"))
        text, image = load_probs(task, "text_cnn", "test"), load_probs(task, "image_mlp", "test")
        simple = {"averaged probabilities": labels([(t + i) / 2 for t, i in zip(text, image)]),
                  "better modality per event": better_modality_per_event(task)}
        for name, preds in simple.items():
            add(f"{name}, macro-F1", task, float(np.mean([macro_f1(y, p, n) for p in preds])))
            add_gap(f"fusion - {name}", task, y, fusion, preds, n)

    features = load_feature_cache()
    for task in ("A", "B"):
        n = len(get_task(task).classes)
        test = load_split(task, "test")
        a, b = (torch.nn.functional.normalize(torch.stack([features[i] for i in df["image_id"]]), dim=1)
                for df in (test, load_split(task, "train")))
        closest = (a @ b.T).max(dim=1).values.numpy()
        keep = closest <= DUPLICATE_COSINE
        y = test["y"].to_numpy()
        add(f"test images with a training image above cosine {DUPLICATE_COSINE}", task, int((~keep).sum()))
        add("fusion macro-F1 without them", task,
            float(np.mean([macro_f1(y[keep], p[keep], n) for p in labels(load_probs(task, "fusion_cnn", "test"))])))

    table = pd.DataFrame(rows).round(4)
    table.to_csv(TABLES_DIR / "robustness.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
