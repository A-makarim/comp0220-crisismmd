"""Per-event evaluation of the final test predictions (Parts A and B).

The test split mixes seven disasters. For each event this script reports macro-F1 of the
text, image and fusion models (mean and std over the three seeds), paired bootstrap 95% CIs
for the modality gaps within the event, and an *event-prior* baseline that predicts the
training-set majority label of the tweet's event. Per-event macro-F1 averages only over the
classes that occur in that event's test examples; in Part B several events have only one to
three test examples of some class, so their per-event scores are noisy (min_class_support).

No model is retrained; the script only reads the splits and results/predictions/*_test.csv.

Outputs:
* results/tables/per_event.csv        per-event scores for every configuration
* results/tables/per_event_gaps.csv   bootstrap CIs of the modality gaps per event
* results/figures/per_event.png       per-event macro-F1 of text, image and fusion

Usage:
    python scripts/per_event_analysis.py [--resamples 2000]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from crisismmd.data import get_task, load_split  # noqa: E402
from crisismmd.metrics import macro_f1, paired_bootstrap  # noqa: E402
from crisismmd.paths import FIGURES_DIR, PREDICTIONS_DIR, TABLES_DIR  # noqa: E402

SEEDS = (0, 1, 2)
CONFIGS = {
    "A": ("text_cnn", "image_mlp", "fusion_cnn"),
    "B": ("text_cnn", "image_mlp", "fusion_cnn", "fusion_cnn_weighted"),
}
# Modality comparison: all three systems use the same (unweighted) loss.
MODALITIES = {"text": "text_cnn", "image": "image_mlp", "fusion": "fusion_cnn"}
GAPS = (("image", "text"), ("fusion", "image"), ("fusion", "text"))

EVENT_NAMES = {
    "california_wildfires": "California wildfires",
    "hurricane_harvey": "Hurricane Harvey",
    "hurricane_irma": "Hurricane Irma",
    "hurricane_maria": "Hurricane Maria",
    "iraq_iran_earthquake": "Iraq-Iran earthquake",
    "mexico_earthquake": "Mexico earthquake",
    "srilanka_floods": "Sri Lanka floods",
}
STYLE = {  # colour + marker, so the series do not rely on colour alone
    "text": ("#257de0", "o"),
    "image": ("#f47230", "s"),
    "fusion": ("#00b894", "D"),
}


def load_test_predictions(task_key: str, config: str, test: pd.DataFrame) -> list[np.ndarray]:
    """Predicted class indices for each seed, checked against the order of the test split."""
    index = {c: i for i, c in enumerate(get_task(task_key).classes)}
    preds = []
    for seed in SEEDS:
        matches = sorted(PREDICTIONS_DIR.glob(f"R*-{task_key}-{config}-s{seed}_test.csv"))
        if len(matches) != 1:
            raise FileNotFoundError(f"expected one test prediction file for {task_key}/{config}/s{seed}")
        df = pd.read_csv(matches[0], dtype={"image_id": str})
        if not np.array_equal(df["image_id"].to_numpy(), test["image_id"].to_numpy()):
            raise ValueError(f"row order of {matches[0].name} differs from the test split")
        preds.append(df["pred"].map(index).to_numpy())
    return preds


def event_prior(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """Predict the most frequent training label of each test example's event."""
    majority = train.groupby("event_name")["y"].agg(lambda s: s.value_counts().idxmax())
    return test["event_name"].map(majority).to_numpy()


def analyse_task(task_key: str, resamples: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    task = get_task(task_key)
    n_classes = len(task.classes)
    train, test = load_split(task_key, "train"), load_split(task_key, "test")
    preds = {c: load_test_predictions(task_key, c, test) for c in CONFIGS[task_key]}
    prior = event_prior(train, test)
    y = test["y"].to_numpy()

    groups = [("all", np.arange(len(test)))]
    groups += [(ev, np.flatnonzero(test["event_name"].to_numpy() == ev)) for ev in sorted(EVENT_NAMES)]

    score_rows, gap_rows = [], []
    for event, idx in groups:
        labels = sorted(np.unique(y[idx])) if event != "all" else list(range(n_classes))
        train_ev = train if event == "all" else train[train["event_name"] == event]
        row = {
            "task": task_key,
            "event": event,
            "n_test": len(idx),
            "n_train": len(train_ev),
            "classes_in_test": len(labels),
            # per-event macro-F1 is fragile when a class has only a handful of examples
            "min_class_support": int(np.bincount(y[idx], minlength=n_classes)[labels].min()),
            "majority_share_test": round(float(np.bincount(y[idx]).max() / len(idx)), 3),
            "event_prior": round(macro_f1(y[idx], prior[idx], n_classes, labels), 4),
        }
        for config, seed_preds in preds.items():
            scores = [macro_f1(y[idx], p[idx], n_classes, labels) for p in seed_preds]
            row[f"{config}_mean"] = round(float(np.mean(scores)), 4)
            row[f"{config}_std"] = round(float(np.std(scores, ddof=1)), 4)
        score_rows.append(row)

        for a, b in GAPS:
            boot = paired_bootstrap(
                y[idx], [p[idx] for p in preds[MODALITIES[a]]], [p[idx] for p in preds[MODALITIES[b]]],
                n_classes, n_resamples=resamples, labels=labels,
            )
            gap_rows.append({
                "task": task_key, "event": event, "n_test": len(idx), "gap": f"{a}-{b}",
                "diff": round(boot["diff"], 4), "ci95_low": round(boot["ci_low"], 4),
                "ci95_high": round(boot["ci_high"], 4),
                "significant": bool(boot["ci_low"] > 0 or boot["ci_high"] < 0),
            })
        print(f"{task_key} {event:22s} n={len(idx):4d}  "
              + "  ".join(f"{m} {row[f'{c}_mean']:.3f}" for m, c in MODALITIES.items()))
    return pd.DataFrame(score_rows), pd.DataFrame(gap_rows)


def plot(scores: pd.DataFrame, path: Path) -> None:
    # One event order for both panels (largest Part A test set at the top), so rows line up.
    events = scores[(scores["task"] == "A") & (scores["event"] != "all")].sort_values("n_test")["event"].tolist()
    fig, axes = plt.subplots(1, 2, figsize=(5.8, 2.6), sharey=True)
    for ax, task_key in zip(axes, ("A", "B")):
        t = scores[(scores["task"] == task_key) & (scores["event"] != "all")]
        t = t.set_index("event").loc[events].reset_index()
        ypos = np.arange(len(t))
        lo = t[[f"{c}_mean" for c in MODALITIES.values()]].min(axis=1)
        hi = t[[f"{c}_mean" for c in MODALITIES.values()]].max(axis=1)
        ax.hlines(ypos, lo, hi, color="#c8c8c8", linewidth=2, zorder=1)
        for (modality, config), offset in zip(MODALITIES.items(), (-0.12, 0.0, 0.12)):
            colour, marker = STYLE[modality]
            ax.errorbar(t[f"{config}_mean"], ypos + offset, xerr=t[f"{config}_std"], fmt=marker,
                        color=colour, markersize=4.5, markeredgecolor="white", markeredgewidth=0.6,
                        elinewidth=1, capsize=0, label=modality, zorder=3)
        overall = scores[(scores["task"] == task_key) & (scores["event"] == "all")].iloc[0]
        ax.axvline(overall[f"{MODALITIES['fusion']}_mean"], color=STYLE["fusion"][0],
                   linestyle=":", linewidth=1, zorder=0)
        ax.set_yticks(ypos, [EVENT_NAMES[e] for e in t["event"]], fontsize=7)
        for y_, n in zip(ypos, t["n_test"]):
            ax.annotate(f"n={n}", (1.0, y_), xycoords=("axes fraction", "data"), xytext=(3, 0),
                        textcoords="offset points", va="center", fontsize=6.5, color="#6b6b6b")
        ax.set_title(f"Part {task_key}", fontsize=8)
        ax.set_xlabel("test macro-F1", fontsize=7.5)
        ax.tick_params(axis="x", labelsize=7)
        ax.grid(axis="x", color="#e6e6e6", linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="upper center", ncol=3, fontsize=7.5, frameon=False,
               bbox_to_anchor=(0.5, 1.04), handletextpad=0.3, columnspacing=1.5)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--resamples", type=int, default=2000)
    args = parser.parse_args()

    scores, gaps = zip(*(analyse_task(k, args.resamples) for k in ("A", "B")))
    scores, gaps = pd.concat(scores, ignore_index=True), pd.concat(gaps, ignore_index=True)

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    scores.to_csv(TABLES_DIR / "per_event.csv", index=False)
    gaps.to_csv(TABLES_DIR / "per_event_gaps.csv", index=False)
    plot(scores, FIGURES_DIR / "per_event.png")
    print(f"wrote {TABLES_DIR / 'per_event.csv'}, {TABLES_DIR / 'per_event_gaps.csv'}, "
          f"{FIGURES_DIR / 'per_event.png'}")


if __name__ == "__main__":
    main()
