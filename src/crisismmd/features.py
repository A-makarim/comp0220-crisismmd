"""Frozen ResNet18 image encoder and the on-disk feature cache."""

from __future__ import annotations

from pathlib import Path

import torch
from PIL import Image, UnidentifiedImageError
from torch import nn
from torch.utils.data import Dataset
from torchvision.models import ResNet18_Weights, resnet18

from crisismmd.paths import CACHE_DIR

FEATURE_CACHE = CACHE_DIR / "resnet18_imagenet1k_v1.pt"
FEATURE_DIM = 512
WEIGHTS = ResNet18_Weights.IMAGENET1K_V1


def build_encoder() -> nn.Module:
    """ImageNet ResNet18 with the classifier removed, frozen and in eval mode."""
    model = resnet18(weights=WEIGHTS)
    model.fc = nn.Identity()
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


class ImageFiles(Dataset):
    """Loads images with the weights' prescribed preprocessing.

    Unreadable files yield a zero tensor and ``ok=False`` so they can be excluded
    consistently instead of crashing the extraction.
    """

    def __init__(self, image_ids: list[str], paths: list[Path]):
        self.image_ids = image_ids
        self.paths = paths
        self.transform = WEIGHTS.transforms()

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        try:
            with Image.open(self.paths[idx]) as img:
                tensor = self.transform(img.convert("RGB"))
            ok = True
        except (FileNotFoundError, UnidentifiedImageError, OSError):
            tensor = torch.zeros(3, 224, 224)
            ok = False
        return tensor, ok, idx


def load_feature_cache(path: Path = FEATURE_CACHE) -> dict[str, torch.Tensor]:
    """Return a mapping image_id -> 512-d float tensor."""
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run scripts/extract_image_features.py first")
    blob = torch.load(path, map_location="cpu", weights_only=True)
    return dict(zip(blob["image_ids"], blob["features"]))
