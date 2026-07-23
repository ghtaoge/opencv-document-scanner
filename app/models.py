from datetime import datetime

from pydantic import BaseModel, Field, field_validator


class Point(BaseModel):
    x: float = Field(ge=0.0, le=1.0)
    y: float = Field(ge=0.0, le=1.0)


class ProcessRequest(BaseModel):
    corners: list[Point]

    @field_validator("corners")
    @classmethod
    def require_four_corners(cls, value: list[Point]) -> list[Point]:
        if len(value) != 4:
            raise ValueError("必须提供四个角点")
        return value


class ImageSize(BaseModel):
    width: int
    height: int


class DetectionInfo(BaseModel):
    detected: bool
    confidence: float
    review_required: bool
    message: str


class ScanCreated(BaseModel):
    task_id: str
    preview_url: str
    image: ImageSize
    detection: DetectionInfo
    corners: list[Point]
    expires_at: datetime


class ProcessResult(BaseModel):
    task_id: str
    image: ImageSize
    results: dict[str, str]
