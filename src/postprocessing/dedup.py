from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Iterable, List

from src.utils.text import levenshtein_distance


@dataclass
class PlateEvent:
    plate: str
    timestamp: datetime
    zone: str


def hash_plate(plate: str) -> str:
    return hashlib.sha256(plate.encode("utf-8")).hexdigest()


def remove_near_duplicates(events: Iterable[PlateEvent], seconds: int = 20, max_edit_distance: int = 1) -> List[PlateEvent]:
    sorted_events = sorted(events, key=lambda e: e.timestamp)
    deduped: List[PlateEvent] = []

    for event in sorted_events:
        duplicate = False
        for kept in reversed(deduped):
            if event.timestamp - kept.timestamp > timedelta(seconds=seconds):
                break
            if levenshtein_distance(event.plate, kept.plate) <= max_edit_distance:
                duplicate = True
                break

        if not duplicate:
            deduped.append(event)

    return deduped
