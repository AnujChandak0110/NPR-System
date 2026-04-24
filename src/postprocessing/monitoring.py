from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Iterable, List


@dataclass
class PredictionLog:
    timestamp: datetime
    plate: str
    confidence: float
    latency_ms: float
    ground_truth: str | None = None


def average_latency(logs: Iterable[PredictionLog]) -> float:
    vals = [l.latency_ms for l in logs]
    return sum(vals) / max(len(vals), 1)


def rolling_accuracy(logs: List[PredictionLog]) -> float:
    labeled = [l for l in logs if l.ground_truth is not None]
    if not labeled:
        return 0.0
    hits = sum(1 for l in labeled if l.plate == l.ground_truth)
    return hits / len(labeled)


def drift_proxy(logs: List[PredictionLog], threshold: float = 0.75) -> bool:
    # Low confidence trend is a practical proxy for potential drift.
    if not logs:
        return False
    avg_conf = sum(l.confidence for l in logs) / len(logs)
    return avg_conf < threshold
