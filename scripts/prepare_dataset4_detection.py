from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


from src.data.voc import iter_voc_split_dir, dumps_boxes_json


def build_manifests(dataset_root: Path, output_dir: Path, repo_root: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    split_map = {
        "train": "train",
        "val": "valid",
        "test": "test",
    }

    for out_split, folder in split_map.items():
        split_dir = dataset_root / folder
        if not split_dir.exists():
            raise FileNotFoundError(f"Missing split folder: {split_dir}")

        rows = []
        for img_path, xml_path, ann in iter_voc_split_dir(split_dir):
            try:
                rel_img = img_path.resolve().relative_to(repo_root.resolve())
                rel_xml = xml_path.resolve().relative_to(repo_root.resolve())
                img_str = rel_img.as_posix()
                xml_str = rel_xml.as_posix()
            except Exception:
                img_str = str(img_path)
                xml_str = str(xml_path)

            rows.append(
                {
                    "image_path": img_str,
                    "xml_path": xml_str,
                    "width": ann.width,
                    "height": ann.height,
                    "num_objects": len(ann.objects),
                    "annotation_json": dumps_boxes_json(ann),
                }
            )

        df = pd.DataFrame(rows)
        out_path = output_dir / f"dataset4_detection_{out_split}.csv"
        df.to_csv(out_path, index=False)
        print(f"Wrote {len(df)} rows -> {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Dataset 4 (Pascal VOC) detection manifests")
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path("datasets") / "dataset 4" / "indian license",
        help="Path to dataset4 root containing train/valid/test",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts") / "manifests",
        help="Output directory for manifest CSVs",
    )
    args = parser.parse_args()

    build_manifests(args.dataset_root, args.output_dir, repo_root=ROOT)


if __name__ == "__main__":
    main()
