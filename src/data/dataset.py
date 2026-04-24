from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import albumentations as A
import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from src.preprocessing.classical_localization import extract_plate_roi
from src.utils.text import encode_text


def default_train_transform(height: int, width: int) -> A.Compose:
    return A.Compose(
        [
            A.Resize(height, width),
            A.Rotate(limit=8, border_mode=cv2.BORDER_REPLICATE, p=0.5),
            A.GaussianBlur(blur_limit=(3, 5), p=0.3),
            A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.15, p=0.4),
            A.Normalize(),
        ]
    )


def default_eval_transform(height: int, width: int) -> A.Compose:
    return A.Compose([A.Resize(height, width), A.Normalize()])


class NumberPlateDataset(Dataset):
    def __init__(
        self,
        manifest_path: Path,
        images_dir: Path,
        height: int,
        width: int,
        train: bool = True,
    ) -> None:
        self.df = pd.read_csv(manifest_path)
        self.images_dir = images_dir
        self.transform = default_train_transform(height, width) if train else default_eval_transform(height, width)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor | str]:
        row = self.df.iloc[idx]
        img_name = str(row["images"])
        label = str(row["labels"]).upper().strip()
        img_path = self.images_dir / img_name

        image = cv2.imread(str(img_path))
        if image is None:
            raise FileNotFoundError(f"Missing image: {img_path}")

        loc = extract_plate_roi(image)
        image = cv2.cvtColor(loc.crop, cv2.COLOR_BGR2RGB)

        image = self.transform(image=image)["image"]
        image = np.transpose(image, (2, 0, 1)).astype(np.float32)

        target = encode_text(label)
        return {
            "image": torch.from_numpy(image),
            "target": torch.tensor(target, dtype=torch.long),
            "target_len": torch.tensor(len(target), dtype=torch.long),
            "text": label,
        }


def ctc_collate_fn(batch: List[Dict[str, torch.Tensor | str]]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[str]]:
    images = torch.stack([item["image"] for item in batch], dim=0)
    targets = torch.cat([item["target"] for item in batch], dim=0)
    target_lens = torch.stack([item["target_len"] for item in batch], dim=0)
    texts = [str(item["text"]) for item in batch]
    return images, targets, target_lens, texts
