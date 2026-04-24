from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


@dataclass
class Track:
    track_id: int
    centroid: Tuple[int, int]
    miss_count: int = 0


class CentroidTracker:
    def __init__(self, max_miss: int = 8, distance_threshold: float = 80.0) -> None:
        self.max_miss = max_miss
        self.distance_threshold = distance_threshold
        self.next_id = 1
        self.tracks: Dict[int, Track] = {}

    @staticmethod
    def _centroid(box: Tuple[int, int, int, int]) -> Tuple[int, int]:
        x1, y1, x2, y2 = box
        return ((x1 + x2) // 2, (y1 + y2) // 2)

    def update(self, boxes: List[Tuple[int, int, int, int]]) -> Dict[int, Track]:
        detections = [self._centroid(b) for b in boxes]

        if not self.tracks:
            for c in detections:
                self.tracks[self.next_id] = Track(track_id=self.next_id, centroid=c)
                self.next_id += 1
            return self.tracks

        used_dets = set()
        for tid, track in list(self.tracks.items()):
            best_idx = None
            best_dist = float("inf")

            for idx, det in enumerate(detections):
                if idx in used_dets:
                    continue
                dist = float(np.linalg.norm(np.array(det) - np.array(track.centroid)))
                if dist < best_dist:
                    best_dist = dist
                    best_idx = idx

            if best_idx is not None and best_dist <= self.distance_threshold:
                track.centroid = detections[best_idx]
                track.miss_count = 0
                used_dets.add(best_idx)
            else:
                track.miss_count += 1

            if track.miss_count > self.max_miss:
                del self.tracks[tid]

        for idx, det in enumerate(detections):
            if idx not in used_dets:
                self.tracks[self.next_id] = Track(track_id=self.next_id, centroid=det)
                self.next_id += 1

        return self.tracks
