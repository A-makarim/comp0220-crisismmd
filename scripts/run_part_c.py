"""Part C1: robustness of fusion to missing modalities (task A splits).

Hypothesis: training the fusion model with modality dropout, together with 0/1
availability indicators, makes it robust to missing text or images at test time,
at little cost on complete inputs.

Variants (identical architecture, optimiser and budget):

    baseline               simple fusion trained on complete inputs, with indicators
    dropout                modality dropout + indicators            (proposed)
    dropout_no_indicators  modality dropout, indicators removed     (ablation)

Every model is selected on the mean validation macro-F1 over five conditions
(complete; 25% and 50% missing text; 25% and 50% missing images) and evaluated on
the same five test conditions. Missing representations are zeros. The masks are
seeded, so all models see identical missing inputs.

Examples:
    python scripts/run_part_c.py --variant dropout --dropout 0.3 --seeds 0 --run-type exploratory
    python scripts/run_part_c.py --variant baseline --seeds 0 1 2 --run-type final
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from crisismmd.data import CrisisDataset, availability_mask, get_task, load_task  # noqa: E402
from crisismmd.features import load_feature_cache  # noqa: E402
from crisismmd.metrics import classification_report  # noqa: E402
from crisismmd.models import ModelConfig, build_model, count_trainable  # noqa: E402
from crisismmd.paths import CHECKPOINT_DIR, PREDICTIONS_DIR, RESULTS_DIR, TABLES_DIR  # noqa: E402
from crisismmd.runlog import RunLogger  # noqa: E402
from crisismmd.text import Vocabulary  # noqa: E402
from crisismmd.train import TrainConfig, make_loader, predict, set_seed, train  # noqa: E402

FUSION = "fusion_cnn"  # best fusion encoder on Part A validation macro-F1
VARIANTS = {
    "baseline": {"availability_indicators": True, "dropout": False},
    "baseline_no_indicators": {"availability_indicators": False, "dropout": False},
    "dropout": {"availability_indicators": True, "dropout": True},
    "dropout_no_indicators": {"availability_indicators": False, "dropout": True},
}
# condition -> (missing modality, rate); mask seeds differ per split and condition
CONDITIONS = {
    "complete": (None, 0.0),
    "text_25": ("text", 0.25),
    "text_50": ("text", 0.50),
    "image_25": ("image", 0.25),
    "image_50": ("image", 0.50),
}
MASK_SEED = {"dev": 1000, "test": 2000}
SUMMARY = TABLES_DIR / "part_c_runs.csv"


def condition_dataset(df, vocab, features, split: str, condition: str) -> CrisisDataset:
    modality, rate = CONDITIONS[condition]
    n = len(df)
    mask = availability_mask(n, rate, seed=MASK_SEED[split] + list(CONDITIONS).index(condition))
    ones = torch.ones(n)
    return CrisisDataset(
        df, vocab, features,
        text_avail=mask if modality == "text" else ones,
        image_avail=mask if modality == "image" else ones,
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--variant", required=True, choices=list(VARIANTS))
    p.add_argument("--dropout", type=float, default=0.3, help="modality dropout probability per modality")
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--run-type", default="exploratory", choices=["debug", "exploratory", "final"])
    p.add_argument("--max-epochs", type=int, default=TrainConfig.max_epochs)
    p.add_argument("--purpose", default="")
    return p.parse_args()


def run_one(args: argparse.Namespace, seed: int) -> None:
    task = get_task("A")
    spec = VARIANTS[args.variant]
    p_drop = args.dropout if spec["dropout"] else 0.0
    label = args.variant if not spec["dropout"] else f"{args.variant}_p{p_drop:g}"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(seed)

    with RunLogger(
        part="C", task="informative (C1 missing modalities)", model=f"{FUSION}_{label}", seed=seed,
        run_type=args.run_type, purpose=args.purpose, batch_size=64,
        reused_artefacts="cached ResNet18 features",
    ) as run:
        splits = load_task("A")
        features = load_feature_cache()
        vocab = Vocabulary.build(splits["train"]["tweet_text"], min_freq=2)
        run.update(n_train=len(splits["train"]))

        train_ds = CrisisDataset(splits["train"], vocab, features)
        eval_splits = ["dev", "test"] if args.run_type == "final" else ["dev"]
        loaders = {
            split: {c: make_loader(condition_dataset(splits[split], vocab, features, split, c), 256, shuffle=False)
                    for c in CONDITIONS}
            for split in eval_splits
        }

        model = build_model(FUSION, len(vocab), len(task.classes), ModelConfig(),
                            availability_indicators=spec["availability_indicators"], modality_dropout=p_drop)
        cfg = TrainConfig(max_epochs=args.max_epochs)
        result = train(model, make_loader(train_ds, cfg.batch_size, shuffle=True, seed=seed),
                       loaders["dev"], len(task.classes), cfg, device)

        metrics: dict = {}
        prediction_rows = []
        for split in eval_splits:
            metrics[split] = {}
            for condition, loader in loaders[split].items():
                probs, y, _ = predict(model, loader, device)
                metrics[split][condition] = classification_report(y, probs.argmax(1), task.classes)
                if split == "test":
                    ds = loader.dataset
                    prediction_rows.append(pd.DataFrame({
                        "condition": condition, "image_id": ds.image_ids, "label": y, "pred": probs.argmax(1),
                        "text_avail": ds.text_avail.int().numpy(), "image_avail": ds.image_avail.int().numpy(),
                        "p_informative": probs[:, 0].round(6),
                    }))

        exp_dir = RESULTS_DIR / "runs" / run.experiment_id
        exp_dir.mkdir(parents=True, exist_ok=True)
        (exp_dir / "config.json").write_text(json.dumps({"args": vars(args), "seed": seed, "variant": spec,
                                                         "modality_dropout": p_drop, "fusion": FUSION}, indent=2))
        (exp_dir / "history.json").write_text(json.dumps(result.history, indent=2))
        (exp_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
        if prediction_rows:
            pd.concat(prediction_rows).to_csv(PREDICTIONS_DIR / f"{run.experiment_id}_test.csv", index=False)
        CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": model.state_dict(), "vocab": vocab.itos, "variant": args.variant,
                    "modality_dropout": p_drop}, CHECKPOINT_DIR / f"{run.experiment_id}.pt")

        mean_test = (np.mean([metrics["test"][c]["macro_f1"] for c in CONDITIONS]) if "test" in metrics else None)
        run.update(epochs_completed=result.epochs_completed, best_epoch=result.best_epoch,
                   val_macro_f1=round(result.best_val_f1, 4),
                   test_macro_f1=round(float(mean_test), 4) if mean_test is not None else None,
                   status="early-stopped" if result.stopped_early else "completed",
                   notes="val/test macro-F1 = mean over the five missing-input conditions")

    row = {"experiment_id": run.experiment_id, "variant": args.variant, "modality_dropout": p_drop,
           "seed": seed, "run_type": args.run_type, "best_epoch": result.best_epoch,
           "trainable_params": count_trainable(model), "train_time_s": round(result.train_time_s, 2),
           "energy_kwh": run.record.energy_kwh, "emissions_kg": run.record.emissions_kg}
    for split in eval_splits:
        for c in CONDITIONS:
            row[f"{split}_{c}"] = round(metrics[split][c]["macro_f1"], 4)
        row[f"{split}_mean"] = round(float(np.mean([metrics[split][c]["macro_f1"] for c in CONDITIONS])), 4)
    append_summary(row)
    print(f"{run.experiment_id}: " + ", ".join(f"{k} {v}" for k, v in row.items() if k.startswith(("dev_", "test_"))))


def append_summary(row: dict) -> None:
    columns = ["experiment_id", "variant", "modality_dropout", "seed", "run_type", "best_epoch",
               *(f"{s}_{c}" for s in ("dev", "test") for c in [*CONDITIONS, "mean"]),
               "trainable_params", "train_time_s", "energy_kwh", "emissions_kg"]
    SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    new = not SUMMARY.exists()
    with SUMMARY.open("a", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns)
        if new:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in columns})


def main() -> None:
    args = parse_args()
    for seed in args.seeds:
        run_one(args, seed)


if __name__ == "__main__":
    main()
