from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Iterable, List, Tuple

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


from src.preprocessing.classical_localization import extract_plate_roi


@dataclass(frozen=True)
class Box:
    x1: int
    y1: int
    x2: int
    y2: int

    def clip_exclusive(self, width: int, height: int) -> "Box":
        x1 = int(np.clip(self.x1, 0, width))
        y1 = int(np.clip(self.y1, 0, height))
        x2 = int(np.clip(self.x2, 0, width))
        y2 = int(np.clip(self.y2, 0, height))
        return Box(x1=x1, y1=y1, x2=x2, y2=y2)


def iou(a: Box, b: Box) -> float:
    ix1 = max(a.x1, b.x1)
    iy1 = max(a.y1, b.y1)
    ix2 = min(a.x2, b.x2)
    iy2 = min(a.y2, b.y2)

    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)
    inter = iw * ih

    aw = max(0, a.x2 - a.x1)
    ah = max(0, a.y2 - a.y1)
    bw = max(0, b.x2 - b.x1)
    bh = max(0, b.y2 - b.y1)

    union = (aw * ah) + (bw * bh) - inter
    if union <= 0:
        return 0.0
    return float(inter / union)


def parse_gt_boxes(annotation_json: str) -> List[Box]:
    payload = json.loads(annotation_json)
    boxes = payload.get("boxes", [])
    out: List[Box] = []
    for xyxy in boxes:
        if not isinstance(xyxy, list) or len(xyxy) != 4:
            continue
        x1, y1, x2, y2 = map(int, xyxy)
        out.append(Box(x1=x1, y1=y1, x2=x2, y2=y2))
    return out


def iter_samples(df: pd.DataFrame, repo_root: Path) -> Iterable[Tuple[Path, List[Box]]]:
    for _, row in df.iterrows():
        img_path = Path(row["image_path"])
        if not img_path.is_absolute():
            img_path = (repo_root / img_path).resolve()

        gt_boxes = parse_gt_boxes(row["annotation_json"])
        yield img_path, gt_boxes


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate classical localization IoU on VOC dataset manifests")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("artifacts") / "manifests" / "dataset4_detection_test.csv",
        help="Path to manifest CSV produced by scripts/prepare_dataset4_detection.py",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=0,
        help="Optional cap for faster runs (0 = no cap)",
    )
    parser.add_argument(
        "--save-csv",
        type=Path,
        default=Path("artifacts") / "evals" / "localization_dataset4.csv",
        help="Where to write per-image IoU results",
    )
    args = parser.parse_args()

    df = pd.read_csv(args.manifest)
    if df.empty:
        raise ValueError(f"Empty manifest: {args.manifest}")

    ious: List[float] = []
    rows = []

    for idx, (img_path, gt_boxes) in enumerate(iter_samples(df, repo_root=ROOT)):
        if args.max_samples and idx >= args.max_samples:
            break

        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]

        pred = extract_plate_roi(img)
        px1, py1, px2, py2 = pred.bbox
        # Convert inclusive bbox -> exclusive
        pred_box = Box(x1=px1, y1=py1, x2=px2 + 1, y2=py2 + 1).clip_exclusive(w, h)

        clipped_gt = [b.clip_exclusive(w, h) for b in gt_boxes]
        best_iou = 0.0
        if clipped_gt:
            best_iou = max(iou(pred_box, gt_box) for gt_box in clipped_gt)

        ious.append(best_iou)
        rows.append(
            {
                "image_path": str(img_path),
                "pred_x1": pred_box.x1,
                "pred_y1": pred_box.y1,
                "pred_x2": pred_box.x2,
                "pred_y2": pred_box.y2,
                "best_iou": best_iou,
                "num_gt": len(clipped_gt),
            }
        )

    if not ious:
        raise RuntimeError("No samples evaluated (images missing/unreadable?)")

    arr = np.array(ious, dtype=np.float32)
    mean_iou = float(arr.mean())
    median_iou = float(np.median(arr))
    p50 = float(np.quantile(arr, 0.50))
    p75 = float(np.quantile(arr, 0.75))

    def frac_at(t: float) -> float:
        return float((arr >= t).mean())

    print(f"Samples: {len(arr)}")
    print(f"Mean IoU: {mean_iou:.4f}")
    print(f"Median IoU: {median_iou:.4f}")
    print(f"p50 IoU: {p50:.4f} | p75 IoU: {p75:.4f}")
    print(f"IoU>=0.50: {frac_at(0.50):.3f} | IoU>=0.75: {frac_at(0.75):.3f}")

    args.save_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.save_csv, index=False)
    print(f"Saved per-image results -> {args.save_csv}")


if __name__ == "__main__":
    main()
