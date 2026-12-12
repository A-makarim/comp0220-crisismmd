"""Loading the official agreed-label splits and building model-ready tensors."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import Dataset

from crisismmd.paths import DATA_DIR, SPLITS_DIR
from crisismmd.text import Vocabulary

SPLITS = ("train", "dev", "test")


@dataclass(frozen=True)
class Task:
    key: str          # "A" or "B"
    name: str         # name used in the official file names
    classes: tuple[str, ...]


TASKS = {
    "A": Task("A", "informative", ("informative", "not_informative")),
    "B": Task(
        "B",
        "humanitarian",
        (
            "affected_individuals",
            "infrastructure_and_utility_damage",
            "not_humanitarian",
            "other_relevant_information",
            "rescue_volunteering_or_donation_effort",
        ),
    ),
}

# Merge of the original humanitarian labels into the five classes in the brief.
HUMANITARIAN_MERGE = {
    "injured_or_dead_people": "affected_individuals",
    "missing_or_found_people": "affected_individuals",
    "vehicle_damage": "infrastructure_and_utility_damage",
}

EXCLUDED_IMAGES = DATA_DIR / "excluded_images.txt"


def get_task(key: str) -> Task:
    try:
        return TASKS[key.upper()]
    except KeyError:
        raise ValueError(f"unknown task {key!r}; expected one of {list(TASKS)}") from None


def load_excluded_images(path: Path = EXCLUDED_IMAGES) -> set[str]:
    """Image ids that are missing or unreadable; excluded from every model."""
    if not path.exists():
        return set()
    return {line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()}


def load_split(task: str | Task, split: str, *, exclude: set[str] | None = None) -> pd.DataFrame:
    """Read one official split with string ids and a merged integer label."""
    task = get_task(task) if isinstance(task, str) else task
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}")
    path = SPLITS_DIR / f"task_{task.name}_text_img_agreed_lab_{split}.tsv"
    df = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False, quoting=3)

    df["label"] = df["label"].replace(HUMANITARIAN_MERGE)
    unknown = set(df["label"]) - set(task.classes)
    if unknown:
        raise ValueError(f"unexpected labels in {path.name}: {sorted(unknown)}")
    df["y"] = df["label"].map({c: i for i, c in enumerate(task.classes)}).astype(int)

    if exclude is None:
        exclude = load_excluded_images()
    if exclude:
        df = df[~df["image_id"].isin(exclude)]
    return df.reset_index(drop=True)


def load_task(task: str | Task, **kwargs) -> dict[str, pd.DataFrame]:
    return {split: load_split(task, split, **kwargs) for split in SPLITS}


class CrisisDataset(Dataset):
    """Pre-tensorised examples: token ids, text length, cached image features, label.

    All modalities are always present so that text-only, image-only and fusion models
    see exactly the same examples; each model simply ignores the inputs it does not use.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        vocab: Vocabulary,
        image_features: dict[str, torch.Tensor] | None,
        max_len: int = 64,
        text_avail: torch.Tensor | None = None,
        image_avail: torch.Tensor | None = None,
    ):
        encoded = [vocab.encode(t, max_len) for t in df["tweet_text"]]
        self.tokens = torch.tensor([ids for ids, _ in encoded], dtype=torch.long)
        self.lengths = torch.tensor([n for _, n in encoded], dtype=torch.long)
        self.labels = torch.tensor(df["y"].to_numpy(), dtype=torch.long)
        self.image_ids = df["image_id"].tolist()
        self.tweet_ids = df["tweet_id"].tolist()

        if image_features is not None:
            missing = [i for i in self.image_ids if i not in image_features]
            if missing:
                raise KeyError(f"{len(missing)} images have no cached features, e.g. {missing[:3]}")
            self.images = torch.stack([image_features[i] for i in self.image_ids]).float()
        else:
            self.images = torch.zeros(len(df), 0)

        n = len(df)
        self.text_avail = torch.ones(n) if text_avail is None else text_avail.float()
        self.image_avail = torch.ones(n) if image_avail is None else image_avail.float()

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {
            "tokens": self.tokens[idx],
            "lengths": self.lengths[idx],
            "image": self.images[idx],
            "text_avail": self.text_avail[idx],
            "image_avail": self.image_avail[idx],
            "y": self.labels[idx],
            "index": torch.tensor(idx),
        }


def availability_mask(n: int, missing_rate: float, seed: int) -> torch.Tensor:
    """0/1 mask with exactly ``round(missing_rate * n)`` zeros at seeded random positions.

    The same (n, rate, seed) always yields the same mask, so every model is evaluated
    on identical missing inputs.
    """
    mask = torch.ones(n)
    n_missing = round(missing_rate * n)
    if n_missing:
        g = torch.Generator().manual_seed(seed)
        mask[torch.randperm(n, generator=g)[:n_missing]] = 0.0
    return mask
