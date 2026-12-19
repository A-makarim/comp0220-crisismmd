"""Find and render test examples where fusion helps or fails (Part A analysis).

For each configuration the run with the median validation macro-F1 is used (the same
run as the confusion matrices). Examples are grouped by which models are correct:

* helps: fusion correct, at least one unimodal model wrong
* fails: fusion wrong, at least one unimodal model correct

Within each group the most confident fusion decisions are shown first, so the choice is
deterministic. Outputs a CSV of all disagreements, a markdown table and a figure.

Usage:
    python scripts/fusion_case_study.py --task A --helps 3 --fails 3
"""

from __future__ import annotations

import argparse
import sys
import re
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image, ImageOps  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from crisismmd.data import get_task, load_split  # noqa: E402
from crisismmd.paths import FIGURES_DIR, PREDICTIONS_DIR, RAW_DIR, TABLES_DIR  # noqa: E402

CONFIGS = {"text": "text_cnn", "image": "image_mlp", "fusion": "fusion_cnn"}


def median_run(summary: pd.DataFrame, config: str) -> str:
    row = summary.loc[summary["config"] == config]
    if row.empty:
        raise SystemExit(f"no summary for {config}; run summarise_results.py first")
    return row["median_run"].iloc[0]


def load_predictions(run_id: str) -> pd.DataFrame:
    return pd.read_csv(PREDICTIONS_DIR / f"{run_id}_test.csv", dtype={"tweet_id": str, "image_id": str})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", default="A", choices=["A", "B"])
    parser.add_argument("--helps", type=int, default=3)
    parser.add_argument("--fails", type=int, default=3)
    args = parser.parse_args()
    task = get_task(args.task)

    summary = pd.read_csv(TABLES_DIR / f"summary_{args.task}.csv")
    preds = {name: load_predictions(median_run(summary, cfg)) for name, cfg in CONFIGS.items()}
    test = load_split(args.task, "test")

    df = test[["tweet_id", "image_id", "tweet_text", "image", "label"]].copy()
    for name, p in preds.items():
        assert (p["image_id"].values == df["image_id"].values).all(), "prediction order mismatch"
        df[f"{name}_pred"] = p["pred"].values
        df[f"{name}_conf"] = p[[f"p_{c}" for c in task.classes]].max(axis=1).values
        df[f"{name}_ok"] = df[f"{name}_pred"] == df["label"]

    uni_any_wrong = ~df["text_ok"] | ~df["image_ok"]
    uni_any_right = df["text_ok"] | df["image_ok"]
    helps = df[df["fusion_ok"] & uni_any_wrong].sort_values("fusion_conf", ascending=False)
    fails = df[~df["fusion_ok"] & uni_any_right].sort_values("fusion_conf", ascending=False)
    print(f"test examples: {len(df)}; fusion helps: {len(helps)}; fusion fails: {len(fails)}")
    print(f"  helps where both unimodal models are wrong: {int((helps['text_ok'] | helps['image_ok']).eq(False).sum())}")

    disagreements = pd.concat([helps.assign(group="helps"), fails.assign(group="fails")])
    disagreements.to_csv(TABLES_DIR / f"fusion_disagreements_{args.task}.csv", index=False)

    # One example per agreement pattern, most confident fusion decision first, so the
    # case study covers the distinct ways fusion can help or hurt.
    patterns = [
        ("helps", "fixes image error", df["fusion_ok"] & df["text_ok"] & ~df["image_ok"]),
        ("helps", "fixes text error", df["fusion_ok"] & ~df["text_ok"] & df["image_ok"]),
        ("helps", "both unimodal wrong", df["fusion_ok"] & ~df["text_ok"] & ~df["image_ok"]),
        ("fails", "follows wrong image", ~df["fusion_ok"] & df["text_ok"] & ~df["image_ok"]),
        ("fails", "follows wrong text", ~df["fusion_ok"] & ~df["text_ok"] & df["image_ok"]),
        ("fails", "both unimodal right", ~df["fusion_ok"] & df["text_ok"] & df["image_ok"]),
    ]
    for group, name, mask in patterns:
        print(f"  {group}: {name:22s} {int(mask.sum()):4d}")
    picks = []
    for group, name, mask in patterns:
        subset = df[mask].sort_values("fusion_conf", ascending=False)
        if not subset.empty:
            picks.append(subset.head(1).assign(group=group, pattern=name))
    chosen = pd.concat(picks)
    cols = ["group", "pattern", "tweet_id", "label", "text_pred", "image_pred", "fusion_pred", "fusion_conf",
            "tweet_text"]
    (TABLES_DIR / f"fusion_cases_{args.task}.md").write_text(chosen[cols].to_markdown(index=False), encoding="utf-8")

    n = len(chosen)
    cols_per_row = 3
    rows = -(-n // cols_per_row)
    fig, axes = plt.subplots(rows, cols_per_row, figsize=(1.95 * cols_per_row, 2.45 * rows))
    tick = lambda ok: "✓" if ok else "✗"  # noqa: E731
    for k, (ax, (_, r)) in enumerate(zip(axes.flat, chosen.iterrows())):
        with Image.open(RAW_DIR / r["image"]) as img:
            thumb = ImageOps.pad(img.convert("RGB"), (320, 320), color=(255, 255, 255))
        ax.imshow(thumb)
        ax.set_xticks([])
        ax.set_yticks([])
        colour = "#1a7f37" if r["group"] == "helps" else "#b42318"
        for spine in ax.spines.values():
            spine.set_edgecolor(colour)
            spine.set_linewidth(1.5)
        ax.set_title(
            f"({'abcdef'[k]}) {r['pattern']}\ntrue: {r['label'].replace('_', ' ')}\n"
            f"text {tick(r['text_ok'])}  image {tick(r['image_ok'])}  fusion {tick(r['fusion_ok'])}",
            fontsize=7, color=colour,
        )
        text = re.sub(r"https?://\S+|[^\x00-\x7f]+\d?", "", r["tweet_text"])
        caption = "\n".join(textwrap.wrap(" ".join(text.split()), 34)[:4])
        ax.text(0.5, -0.03, caption, transform=ax.transAxes, ha="center", va="top", fontsize=6.5)
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    fig.tight_layout(h_pad=2)
    out = FIGURES_DIR / f"fusion_cases_{args.task}.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
