"""Training with early stopping on validation macro-F1."""

from __future__ import annotations

import copy
import random
import time
from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from crisismmd.metrics import macro_f1


@dataclass
class TrainConfig:
    lr: float = 1e-3
    batch_size: int = 64
    max_epochs: int = 20
    patience: int = 3
    weight_decay: float = 0.0


@dataclass
class TrainResult:
    best_epoch: int
    best_val_f1: float
    epochs_completed: int
    stopped_early: bool
    train_time_s: float
    history: list[dict] = field(default_factory=list)


def set_seed(seed: int) -> None:
    """Seed every RNG and make cuDNN deterministic."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def make_loader(dataset: Dataset, batch_size: int, shuffle: bool, seed: int = 0, sampler=None) -> DataLoader:
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle and sampler is None,
        sampler=sampler,
        generator=generator,
        num_workers=0,  # data is already tensorised in memory
    )


def _to_device(batch: dict, device: torch.device) -> dict:
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray, float]:
    """Return (probabilities, labels, mean cross-entropy loss) in dataset order."""
    model.eval()
    probs, labels, losses = [], [], []
    for batch in loader:
        batch = _to_device(batch, device)
        logits = model(batch)
        losses.append(nn.functional.cross_entropy(logits, batch["y"], reduction="sum").item())
        probs.append(torch.softmax(logits, dim=1).cpu())
        labels.append(batch["y"].cpu())
    y = torch.cat(labels).numpy()
    return torch.cat(probs).numpy(), y, sum(losses) / len(y)


def train(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader | dict[str, DataLoader],
    n_classes: int,
    cfg: TrainConfig,
    device: torch.device,
    class_weights: torch.Tensor | None = None,
    log=print,
) -> TrainResult:
    """Train with Adam; keep the weights with the best validation macro-F1.

    ``val_loader`` may be a dict of named loaders (e.g. validation with 0%, 25% and 50%
    missing inputs); model selection then uses their mean macro-F1.
    Stops after ``cfg.patience`` epochs without improvement or at ``cfg.max_epochs``.
    The model is left holding the best weights.
    """
    model.to(device)
    optimiser = torch.optim.Adam(
        (p for p in model.parameters() if p.requires_grad), lr=cfg.lr, weight_decay=cfg.weight_decay
    )
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device) if class_weights is not None else None)

    best_f1, best_epoch, best_state = -1.0, 0, None
    history: list[dict] = []
    epochs_without_improvement = 0
    start = time.perf_counter()

    for epoch in range(1, cfg.max_epochs + 1):
        model.train()
        total_loss, n_seen = 0.0, 0
        for batch in train_loader:
            batch = _to_device(batch, device)
            optimiser.zero_grad(set_to_none=True)
            loss = criterion(model(batch), batch["y"])
            loss.backward()
            optimiser.step()
            # CrossEntropyLoss with class weights divides by the sum of the targets' weights,
            # so weight each batch by that sum to get the epoch's weighted mean loss.
            batch_weight = (class_weights[batch["y"].cpu()].sum().item()
                            if class_weights is not None else len(batch["y"]))
            total_loss += loss.item() * batch_weight
            n_seen += batch_weight

        # One loader, or several named validation conditions whose macro-F1 is averaged.
        loaders = val_loader if isinstance(val_loader, dict) else {"val": val_loader}
        scores, losses, accs = {}, [], []
        for name, loader in loaders.items():
            val_probs, val_y, loss_value = predict(model, loader, device)
            scores[name] = macro_f1(val_y, val_probs.argmax(1), n_classes)
            losses.append(loss_value)
            accs.append(float((val_probs.argmax(1) == val_y).mean()))
        val_f1 = sum(scores.values()) / len(scores)
        val_loss = sum(losses) / len(losses)
        record = {
            "epoch": epoch,
            "train_loss": total_loss / n_seen,
            "val_loss": val_loss,
            "val_macro_f1": val_f1,
            "val_accuracy": sum(accs) / len(accs),
        }
        if len(scores) > 1:
            record.update({f"val_macro_f1_{k}": v for k, v in scores.items()})
        history.append(record)
        log(f"  epoch {epoch:2d}  train_loss {total_loss / n_seen:.4f}  val_loss {val_loss:.4f}  val_macro_f1 {val_f1:.4f}")

        if val_f1 > best_f1:
            best_f1, best_epoch = val_f1, epoch
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= cfg.patience:
                break

    model.load_state_dict(best_state)
    return TrainResult(
        best_epoch=best_epoch,
        best_val_f1=best_f1,
        epochs_completed=len(history),
        stopped_early=len(history) < cfg.max_epochs,
        train_time_s=time.perf_counter() - start,
        history=history,
    )


def class_weights_from_labels(labels: np.ndarray, n_classes: int) -> torch.Tensor:
    """Inverse-frequency weights ``N / (K * n_c)`` computed from training labels only."""
    counts = np.bincount(labels, minlength=n_classes).astype(float)
    if (counts == 0).any():
        raise ValueError("every class needs at least one training example")
    return torch.tensor(len(labels) / (n_classes * counts), dtype=torch.float32)


def balanced_sampler(labels: np.ndarray, n_classes: int, seed: int) -> WeightedRandomSampler:
    """Sample with replacement so that every class is drawn equally often on average."""
    weights = class_weights_from_labels(labels, n_classes)[torch.as_tensor(labels)]
    return WeightedRandomSampler(weights, len(labels), replacement=True, generator=torch.Generator().manual_seed(seed))
