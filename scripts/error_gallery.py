"""Render selected misclassified test examples as a figure for the report.

Examples are picked by image id from the error pool written by part_b_analysis.py,
so the figure shows exactly the cases discussed in the text.

Usage:
    python scripts/error_gallery.py --config fusion_cnn_weighted \
        --image-ids 909417096026759168_0 904595378590371840_0 921867940882014208_0 911824866352832512_0
"""

from __future__ import annotations

import argparse
import sys
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image, ImageOps  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from crisismmd.paths import FIGURES_DIR, RAW_DIR, TABLES_DIR  # noqa: E402


def short(label: str) -> str:
    return label.replace("_or_donation_effort", "/donation").replace("_and_utility", "").replace("_", " ")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="fusion_cnn_weighted")
    parser.add_argument("--image-ids", nargs="+", required=True)
    parser.add_argument("--output", default="errors_B.png")
    args = parser.parse_args()

    errors = pd.read_csv(TABLES_DIR / "errors_B.csv", dtype=str)
    errors = errors[errors["config"] == args.config].set_index("image_id")
    missing = [i for i in args.image_ids if i not in errors.index]
    if missing:
        raise SystemExit(f"not in the error pool of {args.config}: {missing}")

    fig, axes = plt.subplots(1, len(args.image_ids), figsize=(3.2 * len(args.image_ids), 4.2))
    for k, (ax, image_id) in enumerate(zip(axes, args.image_ids), 1):
        row = errors.loc[image_id]
        with Image.open(RAW_DIR / row["image"]) as img:
            ax.imshow(ImageOps.pad(img.convert("RGB"), (320, 320), color=(255, 255, 255)))
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"({k}) true: {short(row['label'])}\npredicted: {short(row['pred'])} "
                     f"(p={float(row['confidence']):.2f})", fontsize=7.5)
        text = row["tweet_text"].replace("&amp;", "&")
        ax.text(0.5, -0.03, "\n".join(textwrap.wrap(text, 40)[:4]), transform=ax.transAxes,
                ha="center", va="top", fontsize=6.8)
    fig.tight_layout()
    out = FIGURES_DIR / args.output
    fig.savefig(out, dpi=200, bbox_inches="tight")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
