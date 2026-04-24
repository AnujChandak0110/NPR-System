from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np


@dataclass
class PlateCropResult:
    crop: np.ndarray
    bbox: Tuple[int, int, int, int]
    corners: np.ndarray


def threshold_segmentation(gray: np.ndarray) -> np.ndarray:
    _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return th


def region_growing(gray: np.ndarray, seed: Tuple[int, int], tolerance: int = 15) -> np.ndarray:
    h, w = gray.shape
    sy, sx = seed
    sy = int(np.clip(sy, 0, h - 1))
    sx = int(np.clip(sx, 0, w - 1))

    seed_value = int(gray[sy, sx])
    visited = np.zeros((h, w), dtype=np.uint8)
    mask = np.zeros((h, w), dtype=np.uint8)

    q = deque([(sy, sx)])
    visited[sy, sx] = 1

    while q:
        y, x = q.popleft()
        if abs(int(gray[y, x]) - seed_value) <= tolerance:
            mask[y, x] = 255
            for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if 0 <= ny < h and 0 <= nx < w and not visited[ny, nx]:
                    visited[ny, nx] = 1
                    q.append((ny, nx))

    return mask


def edge_contour_segmentation(gray: np.ndarray) -> Optional[np.ndarray]:
    edges = cv2.Canny(gray, 80, 200)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    best = None
    best_score = -1.0
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if h == 0:
            continue
        aspect = w / float(h)
        area = w * h
        if 2.0 <= aspect <= 6.5:
            score = area
            if score > best_score:
                best = cnt
                best_score = score

    return best


def harris_corners(gray: np.ndarray, region_mask: Optional[np.ndarray] = None) -> np.ndarray:
    gray_f = np.float32(gray)
    dst = cv2.cornerHarris(gray_f, 2, 3, 0.04)
    dst = cv2.dilate(dst, None)
    threshold = 0.01 * dst.max()
    ys, xs = np.where(dst > threshold)
    pts = np.stack([xs, ys], axis=1) if len(xs) else np.empty((0, 2), dtype=np.int32)

    if region_mask is not None and len(pts):
        keep = region_mask[pts[:, 1], pts[:, 0]] > 0
        pts = pts[keep]
    return pts


def _bbox_from_mask(mask: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return None
    x1, x2 = int(xs.min()), int(xs.max())
    y1, y2 = int(ys.min()), int(ys.max())
    return x1, y1, x2, y2


def extract_plate_roi(image_bgr: np.ndarray) -> PlateCropResult:
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    th_mask = threshold_segmentation(gray)
    seed = (gray.shape[0] // 2, gray.shape[1] // 2)
    rg_mask = region_growing(gray, seed=seed, tolerance=18)

    contour = edge_contour_segmentation(gray)
    edge_mask = np.zeros_like(gray)
    if contour is not None:
        cv2.drawContours(edge_mask, [contour], -1, 255, thickness=cv2.FILLED)

    combo_mask = cv2.bitwise_or(th_mask, rg_mask)
    combo_mask = cv2.bitwise_and(combo_mask, cv2.bitwise_or(edge_mask, th_mask))

    corners = harris_corners(gray, combo_mask)
    bbox = _bbox_from_mask(combo_mask)

    if bbox is None:
        h, w = gray.shape
        bbox = (0, 0, w - 1, h - 1)

    x1, y1, x2, y2 = bbox
    x1, y1 = max(x1 - 4, 0), max(y1 - 4, 0)
    x2, y2 = min(x2 + 4, gray.shape[1] - 1), min(y2 + 4, gray.shape[0] - 1)

    crop = image_bgr[y1 : y2 + 1, x1 : x2 + 1]

    if len(corners) >= 4:
        sel = corners[np.lexsort((corners[:, 1], corners[:, 0]))]
        corners = sel[: min(20, len(sel))]

    return PlateCropResult(crop=crop, bbox=(x1, y1, x2, y2), corners=corners)
