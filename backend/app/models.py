"""Pydantic request/response schemas."""
from typing import Optional, Any
from pydantic import BaseModel, Field


class ClassIn(BaseModel):
    name: str
    coco_id: Optional[int] = None
    color: Optional[str] = None        # hex; assigned from the palette if omitted
    prompt: Optional[str] = None       # open-vocab search words (else the name is used)
    project_id: Optional[int] = None   # defaults to the current/default project


class ClassPatch(BaseModel):
    name: Optional[str] = None
    color: Optional[str] = None
    prompt: Optional[str] = None


class ClassOut(BaseModel):
    id: int
    project_id: int
    name: str
    coco_id: Optional[int] = None
    color: Optional[str] = None
    prompt: Optional[str] = None


class ProjectIn(BaseModel):
    name: str
    task: str = "both"                 # detect | segment | both
    template_id: Optional[str] = None  # optional starter label set to copy in
    labels: Optional[list[str]] = None # or an explicit list of starter labels


class ProjectPatch(BaseModel):
    name: Optional[str] = None
    task: Optional[str] = None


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
