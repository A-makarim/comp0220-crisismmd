"""Tweet normalisation, tokenisation and a training-only vocabulary."""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

PAD, UNK = "<pad>", "<unk>"
URL, USER, NUM = "<url>", "<user>", "<num>"

_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_USER_RE = re.compile(r"@\w+")
_NUM_RE = re.compile(r"\b\d+(?:[.,:]\d+)*\b")
# Words (keeping internal apostrophes), the placeholder tokens and a few punctuation marks
# that carry tone. Everything else, including mis-encoded emoji bytes, is dropped.
_TOKEN_RE = re.compile(r"<url>|<user>|<num>|[a-z]+(?:'[a-z]+)?|[!?]")


def normalise(text: str) -> str:
    """Lowercase and replace URLs, user mentions and numbers with placeholders."""
    text = text.lower()
    text = _URL_RE.sub(f" {URL} ", text)
    text = _USER_RE.sub(f" {USER} ", text)
    text = _NUM_RE.sub(f" {NUM} ", text)
    text = text.replace("#", " ")  # keep hashtag words: "#hurricaneharvey" -> "hurricaneharvey"
    return text


def tokenize(text: str) -> list[str]:
    tokens = _TOKEN_RE.findall(normalise(text))
    if tokens and tokens[0] == "rt":  # retweet marker carries no content
        tokens = tokens[1:]
    return tokens


class Vocabulary:
    """Token-to-index mapping built from training tweets only."""

    def __init__(self, itos: list[str]):
        if itos[:2] != [PAD, UNK]:
            raise ValueError("vocabulary must start with <pad>, <unk>")
        self.itos = list(itos)
        self.stoi = {tok: i for i, tok in enumerate(self.itos)}

    @property
    def pad_index(self) -> int:
        return 0

    @property
    def unk_index(self) -> int:
        return 1

    def __len__(self) -> int:
        return len(self.itos)

    @classmethod
    def build(cls, texts: Iterable[str], min_freq: int = 2, max_size: int | None = None) -> "Vocabulary":
        counts = Counter(tok for text in texts for tok in tokenize(text))
        kept = [tok for tok, c in counts.most_common(max_size) if c >= min_freq]
        return cls([PAD, UNK] + kept)

    def encode(self, text: str, max_len: int = 64) -> tuple[list[int], int]:
        """Return (padded ids, true length). Length is at least 1 so packed RNNs work."""
        ids = [self.stoi.get(tok, self.unk_index) for tok in tokenize(text)][:max_len]
        length = max(len(ids), 1)
        ids = ids + [self.pad_index] * (max_len - len(ids))
        return ids, length

    def coverage(self, texts: Iterable[str]) -> float:
        """Share of tokens in ``texts`` that are in the vocabulary."""
        total = known = 0
        for text in texts:
            for tok in tokenize(text):
                total += 1
                known += tok in self.stoi
        return known / total if total else 0.0

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps(self.itos), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "Vocabulary":
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))
