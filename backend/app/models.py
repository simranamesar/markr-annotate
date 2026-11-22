"""Pydantic request/response schemas."""
from typing import Optional, Any
from pydantic import BaseModel, Field


class ClassIn(BaseModel):
    name: str
    coco_id: Optional[int] = None


class ClassOut(BaseModel):
    id: int
    name: str
    coco_id: Optional[int] = None


class AnnotationIn(BaseModel):
    class_id: int
    bbox: list[float] = Field(..., description="[x, y, w, h] in pixels")
    segmentation: Optional[list[list[float]]] = Field(
        None, description="List of polygons, each a flat [x1,y1,x2,y2,...] list"
    )
    source: str = "manual"            # manual | proposal | edited
    confidence: Optional[float] = None
    status: str = "confirmed"         # confirmed | proposed | rejected
    round: int = 0


class AnnotationOut(AnnotationIn):
    id: int
    image_id: int
    created_at: float
    updated_at: float


class EventIn(BaseModel):
    image_id: Optional[int] = None
    annotation_id: Optional[int] = None
    type: str
    mode: str = "manual"
    t_start: Optional[float] = None
    t_end: Optional[float] = None
    clicks: int = 0
    vertices: int = 0
    meta: Optional[dict[str, Any]] = None
