from __future__ import annotations

import csv
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, UploadFile

from src.api.pipeline import NPRPipeline
from src.api.schemas import HealthResponse, PredictResponse


app = FastAPI(title="CV+CNN+Transformer NPR API", version="1.0.0")
pipeline = NPRPipeline(checkpoint_path=Path("artifacts/checkpoints/best_model.pt"))
analytics_file = Path("artifacts/analytics/events.csv")


def append_event(plate: str, zone: str, confidence: float) -> None:
    analytics_file.parent.mkdir(parents=True, exist_ok=True)
    file_exists = analytics_file.exists()

    with analytics_file.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["plate", "zone", "timestamp", "confidence"])
        writer.writerow([
            plate,
            zone,
            datetime.now(timezone.utc).isoformat(),
            round(confidence, 4),
        ])


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok", model_loaded=pipeline.loaded)


@app.post("/predict", response_model=PredictResponse)
async def predict(file: UploadFile = File(...), zone: str = Form("A")) -> PredictResponse:
    content = await file.read()
    arr = np.frombuffer(content, dtype=np.uint8)
    image = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if image is None:
        return PredictResponse(plate="INVALID_IMAGE", confidence=0.0, bbox=[0, 0, 0, 0])

    out = pipeline.predict(image)
    append_event(plate=out.plate, zone=(zone or "A").strip().upper(), confidence=out.confidence)
    return PredictResponse(plate=out.plate, confidence=out.confidence, bbox=list(out.bbox))
