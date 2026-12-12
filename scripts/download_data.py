"""Download CrisisMMD v2.0 images/annotations and the official agreed-label splits.

The original CrisisNLP download site is no longer reachable, so we use:

* images and per-event annotations: the QCRI Hugging Face mirror, pinned to the
  revision recommended by the module team. Only the images referenced by the task
  splits are fetched, one file at a time with a rate limiter, because bulk snapshot
  downloads hit the Hub's API rate limit;
* task splits: the official ``task_*_text_img_agreed_lab_*.tsv`` files, fetched from
  a public mirror at a pinned commit and verified by SHA-256.

Usage:
    python scripts/download_data.py            # splits + images (~1.5 GB, resumable)
    python scripts/download_data.py --splits-only
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from crisismmd.paths import RAW_DIR, SPLITS_DIR  # noqa: E402

HF_REPO = "QCRI/CrisisMMD"
HF_REVISION = "10a5626ba112ab9c50369c473a2062bcf205d708"

SPLITS_MIRROR = (
    "https://raw.githubusercontent.com/surajjunni/crisisMMD/"
    "6c7adaf52cfd3b1dffcd9a4f1176a9b5ca0e47de"
)
SPLIT_SHA256 = {
    "task_informative_text_img_agreed_lab_train.tsv": "d756c3d43e088b23c4773592282d1783ebf333cbf8f0bf6a38c019978919728a",
    "task_informative_text_img_agreed_lab_dev.tsv": "53ee3fa7a350a61ca5683d861e6a7d67d3fc0aebb0fabae698109b01559d3769",
    "task_informative_text_img_agreed_lab_test.tsv": "10286c6b25b45a01cc3bb77bd97c6c8c2939d9b663af57a8da2ec64773def14e",
    "task_humanitarian_text_img_agreed_lab_train.tsv": "977dc251bbc899ada38d34a83cd41d2bfc73610ef6c32c8896a1bdac53993156",
    "task_humanitarian_text_img_agreed_lab_dev.tsv": "cbed4871e2c7c7853efe1e4908949cfa558c7d0b638d4971298d1d5da260da90",
    "task_humanitarian_text_img_agreed_lab_test.tsv": "a4cd5bb0f348a0817f31b4aed076a92cea350e03256c58f051605cde666d0f97",
}
EXPECTED_ROWS = {
    "informative": {"train": 9601, "dev": 1573, "test": 1534},
    "humanitarian": {"train": 6126, "dev": 998, "test": 955},
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_splits() -> None:
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    for name, expected in SPLIT_SHA256.items():
        target = SPLITS_DIR / name
        if not target.exists() or sha256(target) != expected:
            print(f"downloading {name}")
            urllib.request.urlretrieve(f"{SPLITS_MIRROR}/{name}", target)
        if sha256(target) != expected:
            raise RuntimeError(f"checksum mismatch for {name}")

    for task, sizes in EXPECTED_ROWS.items():
        for split, n in sizes.items():
            rows = read_split(task, split)
            if len(rows) != n:
                raise RuntimeError(f"{task}/{split}: expected {n} rows, found {len(rows)}")
            print(f"  {task:12s} {split:5s} {len(rows):5d} rows  ok")


def read_split(task: str, split: str) -> list[dict[str, str]]:
    path = SPLITS_DIR / f"task_{task}_text_img_agreed_lab_{split}.tsv"
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


EVENTS = (
    "california_wildfires", "hurricane_harvey", "hurricane_irma", "hurricane_maria",
    "iraq_iran_earthquake", "mexico_earthquake", "srilanka_floods",
)
REQUESTS_PER_SECOND = 6  # stays well inside the Hub's anonymous rate limit


class RateLimiter:
    """Spaces requests evenly across threads."""

    def __init__(self, per_second: float):
        self.interval = 1.0 / per_second
        self.lock = threading.Lock()
        self.next_time = time.monotonic()

    def wait(self) -> None:
        with self.lock:
            now = time.monotonic()
            delay = self.next_time - now
            self.next_time = max(now, self.next_time) + self.interval
        if delay > 0:
            time.sleep(delay)


def fetch(rel_path: str, limiter: RateLimiter, retries: int = 8) -> bool:
    """Download one repository file into RAW_DIR, backing off on HTTP 429."""
    target = RAW_DIR / rel_path
    if target.is_file() and target.stat().st_size > 0:
        return True
    target.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://huggingface.co/datasets/{HF_REPO}/resolve/{HF_REVISION}/{rel_path}"
    for attempt in range(retries):
        limiter.wait()
        try:
            with urllib.request.urlopen(url, timeout=60) as resp:
                payload = resp.read()
            tmp = target.with_suffix(target.suffix + ".part")
            tmp.write_bytes(payload)
            tmp.replace(target)
            return True
        except urllib.error.HTTPError as err:
            if err.code == 404:
                return False
            wait = int(err.headers.get("Retry-After") or 0) or 30 * (attempt + 1)
            if err.code != 429:
                wait = 2 ** attempt
            time.sleep(wait)
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            time.sleep(2 ** attempt)
    return False


def download_images(workers: int = 6) -> None:
    """Fetch the per-event annotations and every image used by the task splits."""
    needed = sorted(
        {row["image"] for task, sizes in EXPECTED_ROWS.items() for split in sizes for row in read_split(task, split)}
    )
    files = [f"files_individual_events/{e}_final_data.tsv" for e in EVENTS] + ["README.md"] + needed
    todo = [f for f in files if not (RAW_DIR / f).is_file()]
    print(f"{len(needed)} images used by the splits; {len(todo)} files left to download")

    limiter = RateLimiter(REQUESTS_PER_SECOND)
    failed = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(fetch, f, limiter): f for f in todo}
        for i, future in enumerate(as_completed(futures), 1):
            if not future.result():
                failed.append(futures[future])
            if i % 500 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)} done, {len(failed)} failed", flush=True)
    if failed:
        print(f"could not download {len(failed)} files; rerun the script to retry")


def check_images() -> None:
    missing = []
    for task, sizes in EXPECTED_ROWS.items():
        for split in sizes:
            for row in read_split(task, split):
                if not (RAW_DIR / row["image"]).is_file():
                    missing.append(f"{task}\t{split}\t{row['image_id']}\t{row['image']}")
    report = SPLITS_DIR.parent / "missing_images.tsv"
    report.write_text("task\tsplit\timage_id\tpath\n" + "\n".join(missing) + "\n", encoding="utf-8")
    print(f"missing images: {len(missing)} (listed in {report.relative_to(SPLITS_DIR.parents[1])})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--splits-only", action="store_true", help="skip the image download")
    args = parser.parse_args()

    download_splits()
    if not args.splits_only:
        download_images()
        check_images()


if __name__ == "__main__":
    main()
