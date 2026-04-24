from __future__ import annotations

from typing import Iterable, List

try:
    import Levenshtein
except ImportError:  # pragma: no cover
    Levenshtein = None


CHARS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
BLANK_TOKEN = "_"
VOCAB = BLANK_TOKEN + CHARS
CHAR2IDX = {c: i for i, c in enumerate(VOCAB)}
IDX2CHAR = {i: c for c, i in CHAR2IDX.items()}


def encode_text(text: str) -> List[int]:
    return [CHAR2IDX[c] for c in text if c in CHAR2IDX and c != BLANK_TOKEN]


def decode_ctc(indices: Iterable[int]) -> str:
    out: List[str] = []
    prev = None
    for idx in indices:
        if idx == 0 or idx == prev:
            prev = idx
            continue
        out.append(IDX2CHAR.get(int(idx), ""))
        prev = idx
    return "".join(out)


def levenshtein_distance(a: str, b: str) -> int:
    if Levenshtein is not None:
        return int(Levenshtein.distance(a, b))

    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i]
        for j, cb in enumerate(b, 1):
            insertions = prev[j] + 1
            deletions = curr[j - 1] + 1
            substitutions = prev[j - 1] + (ca != cb)
            curr.append(min(insertions, deletions, substitutions))
        prev = curr
    return prev[-1]
