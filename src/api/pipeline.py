from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
import torch

from src.models.cnn_transformer import CNNTransformerNPR
from src.preprocessing.classical_localization import extract_plate_roi
from src.training.losses import greedy_decode
from src.utils.text import VOCAB


@dataclass
class InferenceResult:
    plate: str
    confidence: float
    bbox: Tuple[int, int, int, int]


class NPRPipeline:
    def __init__(self, checkpoint_path: Path | None = None, max_seq_len: int = 12) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = CNNTransformerNPR(vocab_size=len(VOCAB), max_seq_len=max_seq_len)
        self.model.to(self.device)
        self.model.eval()
        self.loaded = False

        if checkpoint_path and checkpoint_path.exists():
            state = torch.load(checkpoint_path, map_location=self.device)
            self.model.load_state_dict(state)
            self.loaded = True

    def _prepare(self, image_bgr: np.ndarray) -> Tuple[torch.Tensor, Tuple[int, int, int, int]]:
        roi = extract_plate_roi(image_bgr)
        crop = cv2.cvtColor(roi.crop, cv2.COLOR_BGR2RGB)
        crop = cv2.resize(crop, (256, 96), interpolation=cv2.INTER_LINEAR)
        crop = crop.astype(np.float32) / 255.0
        crop = np.transpose(crop, (2, 0, 1))
        tensor = torch.from_numpy(crop).unsqueeze(0).to(self.device)
        return tensor, roi.bbox

    def predict(self, image_bgr: np.ndarray) -> InferenceResult:
        x, bbox = self._prepare(image_bgr)

        with torch.no_grad():
            logits = self.model(x)
            probs = torch.softmax(logits, dim=-1)
            conf = float(torch.max(probs, dim=-1).values.mean().item())
            plate = greedy_decode(logits)[0]

        if not plate:
            plate = "UNKNOWN"
            conf = 0.0

        return InferenceResult(plate=plate, confidence=conf, bbox=bbox)
