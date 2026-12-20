"""Train and evaluate one model configuration over one or more seeds.

Every seed is a separate logged run. Outputs per run:

    results/runs/<experiment_id>/config.json, history.json, metrics.json
    results/predictions/<experiment_id>_{dev,test}.csv   per-example probabilities
    checkpoints/<experiment_id>.pt                       best-validation weights
    results/tables/experiments.csv                       one summary row

The test split is only evaluated for ``--run-type final``.

Examples:
    python scripts/run_experiment.py --task A --model fusion_cnn --seeds 0 1 2 --run-type final
    python scripts/run_experiment.py --task B --model fusion_cnn --class-weights --seeds 0 1 2 --run-type final
    python scripts/run_experiment.py --task A --model text_cnn --run-type debug --fraction 0.1 --max-epochs 2
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from crisismmd.data import CrisisDataset, get_task, load_task  # noqa: E402
from crisismmd.features import load_feature_cache  # noqa: E402
from crisismmd.metrics import classification_report  # noqa: E402
from crisismmd.models import MODELS, ModelConfig, build_model, count_trainable  # noqa: E402
from crisismmd.paths import CHECKPOINT_DIR, PREDICTIONS_DIR, RESULTS_DIR, TABLES_DIR  # noqa: E402
from crisismmd.runlog import RunLogger  # noqa: E402
from crisismmd.text import Vocabulary  # noqa: E402
from crisismmd.train import (  # noqa: E402
    TrainConfig,
    balanced_sampler,
    class_weights_from_labels,
    make_loader,
    predict,
    set_seed,
    train,
)

SUMMARY = TABLES_DIR / "experiments.csv"
SUMMARY_COLUMNS = [
    "experiment_id", "task", "model", "variant", "seed", "run_type",
    "best_epoch", "epochs_completed", "val_macro_f1",
    "test_accuracy", "test_macro_f1", "test_weighted_f1",
    "test_pos_precision", "test_pos_recall",
    "trainable_params", "train_time_s", "energy_kwh", "emissions_kg",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", required=True, choices=["A", "B"])
    p.add_argument("--model", required=True, choices=("majority",) + MODELS)
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--run-type", default="exploratory", choices=["debug", "exploratory", "final"])
    p.add_argument("--class-weights", action="store_true", help="inverse-frequency weighted cross-entropy")
    p.add_argument("--balanced-sampler", action="store_true", help="draw training examples with equal class frequency")
    p.add_argument("--variant", default="", help="label for this configuration, e.g. 'weighted'")
    p.add_argument("--fraction", type=float, default=1.0, help="fraction of training data (debug runs)")
    p.add_argument("--max-epochs", type=int, default=TrainConfig.max_epochs)
    p.add_argument("--lr", type=float, default=TrainConfig.lr)
    p.add_argument("--min-freq", type=int, default=2)
    p.add_argument("--cnn-filters", type=int, default=ModelConfig.cnn_filters, help="TextCNN filters per width")
    p.add_argument("--head-hidden", type=int, default=ModelConfig.head_hidden, help="hidden units of the MLP head")
    p.add_argument("--dropout", type=float, default=ModelConfig.dropout)
    p.add_argument("--purpose", default="")
    p.add_argument("--reason", default="", help="reason for a rerun, if any")
    args = p.parse_args()
    changed = any(getattr(args, name) != p.get_default(name)
                  for name in ("cnn_filters", "head_hidden", "dropout", "lr", "min_freq", "balanced_sampler"))
    if changed and not args.variant:
        p.error("give a --variant name when changing a setting, so the runs are not mixed up")
    return args


def save_predictions(path: Path, df: pd.DataFrame, probs: np.ndarray, classes: tuple[str, ...]) -> None:
    out = pd.DataFrame({
        "tweet_id": df["tweet_id"].values,
        "image_id": df["image_id"].values,
        "label": df["label"].values,
        "pred": [classes[i] for i in probs.argmax(1)],
    })
    for i, c in enumerate(classes):
        out[f"p_{c}"] = probs[:, i].round(6)
    out.to_csv(path, index=False)


def append_summary(row: dict) -> None:
    SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    new = not SUMMARY.exists()
    with SUMMARY.open("a", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=SUMMARY_COLUMNS)
        if new:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in SUMMARY_COLUMNS})


def run_one(args: argparse.Namespace, seed: int) -> None:
    task = get_task(args.task)
    n_classes = len(task.classes)
    variant = args.variant or ("weighted" if args.class_weights else "")
    model_label = f"{args.model}_{variant}" if variant else args.model
    model_cfg = ModelConfig(cnn_filters=args.cnn_filters, head_hidden=args.head_hidden, dropout=args.dropout)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(seed)

    # Everything, including data loading, happens inside the logger so that a run that
    # fails early is still recorded.
    with RunLogger(
        part=args.task, task=task.name, model=model_label, seed=seed, run_type=args.run_type,
        purpose=args.purpose, data_fraction=args.fraction,
        batch_size=64, reused_artefacts="cached ResNet18 features", rerun_reason=args.reason,
    ) as run:
        splits = load_task(args.task)
        features = load_feature_cache()
        train_df = splits["train"]
        if args.fraction < 1.0:
            train_df = train_df.sample(frac=args.fraction, random_state=seed).reset_index(drop=True)
        run.update(n_train=len(train_df))

        exp_dir = RESULTS_DIR / "runs" / run.experiment_id
        exp_dir.mkdir(parents=True, exist_ok=True)
        vocab = Vocabulary.build(train_df["tweet_text"], min_freq=args.min_freq)
        datasets = {
            "train": CrisisDataset(train_df, vocab, features),
            "dev": CrisisDataset(splits["dev"], vocab, features),
            "test": CrisisDataset(splits["test"], vocab, features),
        }
        eval_splits = ["dev", "test"] if args.run_type == "final" else ["dev"]
        y_train = datasets["train"].labels.numpy()

        if args.model == "majority":
            majority = int(np.bincount(y_train, minlength=n_classes).argmax())
            probs = {s: np.eye(n_classes)[np.full(len(datasets[s]), majority)] for s in eval_splits}
            history, best_epoch, epochs, params, train_time = [], 0, 0, 0, 0.0
        else:
            model = build_model(args.model, len(vocab), n_classes, model_cfg)
            cfg = TrainConfig(lr=args.lr, max_epochs=args.max_epochs)
            weights = class_weights_from_labels(y_train, n_classes) if args.class_weights else None
            sampler = balanced_sampler(y_train, n_classes, seed) if args.balanced_sampler else None
            result = train(
                model,
                make_loader(datasets["train"], cfg.batch_size, shuffle=True, seed=seed, sampler=sampler),
                make_loader(datasets["dev"], 256, shuffle=False),
                n_classes, cfg, device, class_weights=weights,
            )
            probs = {s: predict(model, make_loader(datasets[s], 256, shuffle=False), device)[0] for s in eval_splits}
            history, best_epoch, epochs = result.history, result.best_epoch, result.epochs_completed
            params, train_time = count_trainable(model), result.train_time_s
            CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
            torch.save({"state_dict": model.state_dict(), "vocab": vocab.itos, "model": args.model,
                        "task": args.task, "seed": seed, "model_config": asdict(model_cfg)},
                       CHECKPOINT_DIR / f"{run.experiment_id}.pt")

        metrics = {}
        for split in eval_splits:
            df = splits[split]
            metrics[split] = classification_report(df["y"].to_numpy(), probs[split].argmax(1), task.classes)
            PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
            save_predictions(PREDICTIONS_DIR / f"{run.experiment_id}_{split}.csv", df, probs[split], task.classes)

        config = {"args": vars(args), "seed": seed, "model_config": asdict(model_cfg),
                  "train_config": asdict(TrainConfig(lr=args.lr, max_epochs=args.max_epochs)),
                  "vocab_size": len(vocab), "n_train": len(train_df), "device": str(device)}
        (exp_dir / "config.json").write_text(json.dumps(config, indent=2))
        (exp_dir / "history.json").write_text(json.dumps(history, indent=2))
        (exp_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))

        val_f1 = metrics["dev"]["macro_f1"]
        test_f1 = metrics["test"]["macro_f1"] if "test" in metrics else None
        run.update(epochs_completed=epochs, best_epoch=best_epoch, val_macro_f1=round(val_f1, 4),
                   test_macro_f1=round(test_f1, 4) if test_f1 is not None else None,
                   status="early-stopped" if 0 < epochs < args.max_epochs else "completed")

    rec = run.record
    test = metrics.get("test", {})
    pos = test.get("per_class", {}).get(task.classes[0], {})
    append_summary({
        "experiment_id": rec.experiment_id, "task": args.task, "model": args.model, "variant": variant,
        "seed": seed, "run_type": args.run_type, "best_epoch": best_epoch, "epochs_completed": epochs,
        "val_macro_f1": round(val_f1, 4),
        "test_accuracy": round(test["accuracy"], 4) if test else "",
        "test_macro_f1": round(test["macro_f1"], 4) if test else "",
        "test_weighted_f1": round(test["weighted_f1"], 4) if test else "",
        "test_pos_precision": round(pos["precision"], 4) if pos else "",
        "test_pos_recall": round(pos["recall"], 4) if pos else "",
        "trainable_params": params, "train_time_s": round(train_time, 2),
        "energy_kwh": rec.energy_kwh, "emissions_kg": rec.emissions_kg,
    })
    print(f"{rec.experiment_id}: val macro-F1 {val_f1:.4f}" + (f", test macro-F1 {test_f1:.4f}" if test_f1 else ""))


def main() -> None:
    args = parse_args()
    for seed in args.seeds:
        run_one(args, seed)


if __name__ == "__main__":
    main()
