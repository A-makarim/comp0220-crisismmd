"""Token-level edits of tweets for counterfactual tests of what the text models rely on.

Every edit works on the token sequence produced by :func:`crisismmd.text.tokenize` and
returns the tokens joined by spaces. Re-tokenising that string gives back exactly the
edited sequence, so an edited tweet is encoded identically to the original except for
the tokens that were deliberately changed.
"""

from __future__ import annotations

import numpy as np

from crisismmd.text import tokenize


def _join(tokens: list[str]) -> str:
    """Join tokens so that tokenising the result gives them back."""
    if tokens and tokens[0] == "rt":
        # the tokenizer drops one leading retweet marker, so add one for it to drop
        tokens = ["rt", *tokens]
    return " ".join(tokens)


def as_tokens_text(text: str) -> str:
    """The tweet as space-joined tokens (encodes the same as the original text)."""
    return _join(tokenize(text))


def remove_token(text: str, token: str) -> str:
    """Drop every occurrence of ``token``."""
    return _join([t for t in tokenize(text) if t != token])


def remove_random_tokens(text: str, n: int, rng: np.random.Generator, protect: str | None = None) -> str:
    """Drop ``n`` randomly chosen tokens, never ``protect`` (control for :func:`remove_token`)."""
    tokens = tokenize(text)
    candidates = [i for i, t in enumerate(tokens) if t != protect]
    drop = set(rng.choice(candidates, size=min(n, len(candidates)), replace=False).tolist()) if candidates else set()
    return _join([t for i, t in enumerate(tokens) if i not in drop])


def append_token(text: str, token: str) -> str:
    """Add ``token`` at the end of the tweet, like a trailing hashtag."""
    return _join([*tokenize(text), token])
