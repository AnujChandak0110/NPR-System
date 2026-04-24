from __future__ import annotations

from typing import Iterable, List


def character_accuracy(preds: Iterable[str], gts: Iterable[str]) -> float:
    correct = 0
    total = 0
    for p, g in zip(preds, gts):
        m = min(len(p), len(g))
        correct += sum(1 for i in range(m) if p[i] == g[i])
        total += max(len(g), 1)
    return (correct / total) if total else 0.0


def full_plate_accuracy(preds: List[str], gts: List[str]) -> float:
    if not gts:
        return 0.0
    hits = sum(1 for p, g in zip(preds, gts) if p == g)
    return hits / len(gts)
