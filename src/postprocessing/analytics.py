from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Dict, Iterable, List


@dataclass
class ParkingObservation:
    plate: str
    zone: str
    timestamp: datetime
    present: bool = True


def occupancy_by_zone(observations: Iterable[ParkingObservation], capacities: Dict[str, int]) -> Dict[str, Dict[str, float]]:
    active = Counter()
    for obs in observations:
        if obs.present:
            active[obs.zone] += 1

    result = {}
    for zone, cap in capacities.items():
        used = active.get(zone, 0)
        ratio = (used / cap) if cap > 0 else 0.0
        result[zone] = {
            "used": float(used),
            "capacity": float(cap),
            "occupancy_ratio": ratio,
        }
    return result


def to_records(observations: Iterable[ParkingObservation]) -> List[Dict[str, str]]:
    return [
        {
            **asdict(obs),
            "timestamp": obs.timestamp.isoformat(),
        }
        for obs in observations
    ]
