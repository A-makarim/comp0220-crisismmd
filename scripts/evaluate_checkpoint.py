"""Evaluate a saved checkpoint on a split, e.g. the selected models in results/checkpoints/.

Usage:
    python scripts/evaluate_checkpoint.py results/checkpoints/task_A_fusion_cnn.pt
    python scripts/evaluate_checkpoint.py results/checkpoints/task_B_fusion_cnn_weighted.pt --split dev
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from crisismmd.data import CrisisDataset, get_task, load_split  # noqa: E402
from crisismmd.features import load_feature_cache  # noqa: E402
from crisismmd.metrics import classification_report  # noqa: E402
from crisismmd.models import ModelConfig, build_model  # noqa: E402
from crisismmd.text import Vocabulary  # noqa: E402
from crisismmd.train import make_loader, predict  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--split", default="test", choices=["dev", "test"])
    args = parser.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    task = get_task(ckpt["task"])
    vocab = Vocabulary(ckpt["vocab"])
    model = build_model(ckpt["model"], len(vocab), len(task.classes),
                        ModelConfig(**ckpt.get("model_config", {})))  # older checkpoints use the defaults
    model.load_state_dict(ckpt["state_dict"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = CrisisDataset(load_split(task.key, args.split), vocab, load_feature_cache())
    probs, y, _ = predict(model.to(device), make_loader(dataset, 256, shuffle=False), device)
    report = classification_report(y, probs.argmax(1), task.classes)
    print(f"task {task.key}, {ckpt['model']}, seed {ckpt['seed']}, {args.split}: "
          f"macro-F1 {report['macro_f1']:.4f}, accuracy {report['accuracy']:.4f}")
    print(json.dumps(report["per_class"], indent=2))


if __name__ == "__main__":
    main()
