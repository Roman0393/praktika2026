from pydantic import BaseModel
from typing import List, Dict, Optional


class DetectionRequest(BaseModel):
    image_path: str
    model_name: str = "yolov8s"
    confidence: float = 0.5


class BoundingBox(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float
    width: float
    height: float


class Detection(BaseModel):
    bbox: BoundingBox
    confidence: float
    class_name: str
    class_id: int


class DetectionResponse(BaseModel):
    image_path: str
    model_used: str
    inference_time_ms: float
    num_detections: int
    detections: List[Detection]
    image_width: int
    image_height: int


class CompareRequest(BaseModel):
    image_path: str
    confidence: float = 0.5


class CompareResponse(BaseModel):
    image_path: str
    models_compared: List[str]
    results: Dict[str, DetectionResponse]


class HealthCheck(BaseModel):
    status: str
    message: str
    loaded_models: List[str]


class ModelInfo(BaseModel):
    name: str
    loaded: bool