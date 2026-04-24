from pydantic import BaseModel


class PredictResponse(BaseModel):
    plate: str
    confidence: float
    bbox: list[int]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
