"""Why does retraining on a CPU not give exactly the GPU results?

Trains the class-weighted Part B fusion model on the GPU and on the CPU with seeds 0 and 1
and compares the validation predictions. The test split is not used. Conditions:

* normal              the final configuration
* no_dropout          dropout switched off
* same_masks          dropout masks always drawn on the CPU, so both devices get the same ones
* same_masks_double   the same, in double instead of single precision

The normal CPU run with seed 0 is also repeated, to see whether a CPU agrees with itself.

Runs are logged in results/runs/device_check_runs.csv, apart from the main run log. That file
also holds a short first trial and two runs that checked this script.
Finished runs are skipped, so with the committed files this only rebuilds
results/tables/device_check.csv.

Usage:
    python scripts/device_check.py
"""

from __future__ import annotations

import sys
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from crisismmd.data import CrisisDataset, load_task  # noqa: E402
from crisismmd.features import load_feature_cache  # noqa: E402
from crisismmd.models import ModelConfig, build_model  # noqa: E402
from crisismmd.paths import PREDICTIONS_DIR, RUN_LOG, TABLES_DIR  # noqa: E402
from crisismmd.runlog import RunLogger  # noqa: E402
from crisismmd.text import Vocabulary  # noqa: E402
from crisismmd.train import TrainConfig, class_weights_from_labels, make_loader, predict, set_seed, train  # noqa: E402

OUT = PREDICTIONS_DIR / "device_check"
LOG = RUN_LOG.with_name("device_check_runs.csv")
SEEDS = (0, 1)
CONDITIONS = ("normal", "no_dropout", "same_masks", "same_masks_double")
_dropout = F.dropout


def cpu_mask_dropout(x: torch.Tensor, p: float = 0.5, training: bool = True, inplace: bool = False) -> torch.Tensor:
    """Dropout whose mask comes from the CPU generator, whatever device ``x`` is on."""
    if not training or p == 0:
        return x
    return x * _dropout(torch.ones(x.shape, dtype=torch.float32), p, True).to(x)


def run_path(condition: str, device: str, seed: int) -> Path:
    return OUT / f"{condition}_{device}_s{seed}.csv"


def run_one(condition: str, device: str, seed: int, repeat: bool = False) -> None:
    path = run_path(condition, "cpu_repeat" if repeat else device, seed)
    if path.exists():
        return
    masks = patch.object(F, "dropout", cpu_mask_dropout) if condition.startswith("same_masks") else nullcontext()
    dtype = torch.float64 if condition.endswith("double") else torch.float32
    with RunLogger(part="B", task="humanitarian", model=f"fusion_cnn_weighted_{condition}", seed=seed,
                   run_type="exploratory", purpose="CPU and GPU training compared", batch_size=64,
                   reused_artefacts="cached ResNet18 features", log_path=LOG) as run, masks:
        set_seed(seed)
        splits = load_task("B")
        features = load_feature_cache()
        vocab = Vocabulary.build(splits["train"]["tweet_text"], min_freq=2)
        data = {s: CrisisDataset(splits[s], vocab, features) for s in ("train", "dev")}
        for d in data.values():
            d.images, d.text_avail, d.image_avail = (t.to(dtype) for t in (d.images, d.text_avail, d.image_avail))
        cfg = TrainConfig()
        model_cfg = ModelConfig(dropout=0.0) if condition == "no_dropout" else ModelConfig()
        model = build_model("fusion_cnn", len(vocab), 5, model_cfg).to(dtype)
        weights = class_weights_from_labels(data["train"].labels.numpy(), 5).to(dtype)
        dev_loader = make_loader(data["dev"], 256, shuffle=False)
        result = train(model, make_loader(data["train"], cfg.batch_size, shuffle=True, seed=seed), dev_loader,
                       5, cfg, torch.device(device), class_weights=weights, log=lambda _: None)
        probs, _, _ = predict(model, dev_loader, torch.device(device))
        run.update(device=device, n_train=len(data["train"]), epochs_completed=result.epochs_completed,
                   best_epoch=result.best_epoch, val_macro_f1=round(result.best_val_f1, 4))
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(probs, columns=[f"p{k}" for k in range(5)]).to_csv(path, index=False, float_format="%.6f")


def compare(condition: str, seed: int, first: Path, second: Path) -> dict:
    a, b = pd.read_csv(first), pd.read_csv(second)
    changed = int((a.to_numpy().argmax(1) != b.to_numpy().argmax(1)).sum())
    return {"comparison": condition, "seed": seed, "n_val": len(a), "changed_predictions": changed,
            "max_probability_diff": round((a - b).abs().to_numpy().max(), 6)}


def main() -> None:
    devices = ("cuda", "cpu")
    wanted = [run_path(c, d, s) for c in CONDITIONS for d in devices for s in SEEDS]
    if not all(p.exists() for p in wanted) and not torch.cuda.is_available():
        sys.exit("some runs are missing and this check needs an NVIDIA GPU")
    for condition in CONDITIONS:
        for device in devices:
            for seed in SEEDS:
                run_one(condition, device, seed)
    run_one("normal", "cpu", 0, repeat=True)

    rows = [compare(f"GPU vs CPU, {c}", s, run_path(c, "cuda", s), run_path(c, "cpu", s))
            for c in CONDITIONS for s in SEEDS]
    rows.append(compare("CPU vs CPU, normal", 0, run_path("normal", "cpu", 0), run_path("normal", "cpu_repeat", 0)))
    table = pd.DataFrame(rows)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(TABLES_DIR / "device_check.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
