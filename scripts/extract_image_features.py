"""Cache 512-d ResNet18 features for every image used by tasks A and B.

The encoder is frozen and in eval mode, so features are computed once and reused by
every image-only and fusion run. Missing or unreadable images are written to
``data/excluded_images.txt`` and excluded from all models.

Usage:
    python scripts/extract_image_features.py [--batch-size 128] [--workers 4]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from crisismmd.data import EXCLUDED_IMAGES, TASKS, load_task  # noqa: E402
from crisismmd.features import FEATURE_CACHE, WEIGHTS, ImageFiles, build_encoder  # noqa: E402
from crisismmd.paths import RAW_DIR  # noqa: E402
from crisismmd.runlog import RunLogger  # noqa: E402


def collect_images() -> tuple[list[str], list[Path]]:
    paths: dict[str, Path] = {}
    for key in TASKS:
        for df in load_task(key, exclude=set()).values():
            for image_id, rel in zip(df["image_id"], df["image"]):
                paths[image_id] = RAW_DIR / rel
    ids = sorted(paths)
    return ids, [paths[i] for i in ids]


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    image_ids, paths = collect_images()
    print(f"{len(image_ids)} unique images, encoding on {device}")

    loader = DataLoader(
        ImageFiles(image_ids, paths),
        batch_size=args.batch_size,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
    )

    with RunLogger(
        part="setup",
        task="A+B",
        model="resnet18_features",
        run_type="final",
        purpose="cache frozen ResNet18 features for all split images",
        n_train=len(image_ids),
        batch_size=args.batch_size,
    ) as run:
        encoder = build_encoder().to(device)
        features = torch.zeros(len(image_ids), 512)
        ok_mask = torch.zeros(len(image_ids), dtype=torch.bool)
        for images, ok, idx in tqdm(loader, desc="encoding"):
            features[idx] = encoder(images.to(device, non_blocking=True)).float().cpu()
            ok_mask[idx] = ok

        bad = [image_ids[i] for i in torch.nonzero(~ok_mask).flatten().tolist()]
        keep = ok_mask.nonzero().flatten()
        FEATURE_CACHE.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "image_ids": [image_ids[i] for i in keep.tolist()],
                "features": features[keep].clone(),
                "weights": str(WEIGHTS),
                "torch_version": str(torch.__version__),
            },
            FEATURE_CACHE,
        )
        EXCLUDED_IMAGES.write_text("".join(f"{i}\n" for i in bad), encoding="utf-8")
        run.update(notes=f"{len(keep)} encoded, {len(bad)} missing or unreadable")

    print(f"saved {len(keep)} features to {FEATURE_CACHE}")
    print(f"excluded {len(bad)} images (listed in {EXCLUDED_IMAGES})")


if __name__ == "__main__":
    main()
