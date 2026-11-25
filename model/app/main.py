"""Markr model service: detector proposals + SAM click-to-mask.

Separate from the API service so the heavy GPU dependencies (torch, transformers)
are isolated and the app keeps working (manual mode) even if this service is down.
Models load lazily, so /health is up immediately and the first /detect or /embed
triggers the (cached) weight download.
"""
import io

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from PIL import Image

from . import config

app = FastAPI(title="Markr Model Service")


@app.get("/health")
def health():
    return {"status": "ok", "device": config.DEVICE,
            "detector": config.DETECTOR_NAME, "sam": config.SAM_MODEL}


def _read_image(raw: bytes) -> Image.Image:
    try:
        return Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception:
        raise HTTPException(400, "invalid image")


@app.post("/detect")
async def detect(file: UploadFile = File(...), conf: float = Form(0.5)):
    from .detector import DETECTOR
    img = _read_image(await file.read())
    try:
        props = [p.__dict__ for p in DETECTOR.predict(img, conf=conf)]
    except Exception as e:  # weights missing / OOM / etc. -> clear 503
        raise HTTPException(503, f"detector unavailable: {e}")
    return {"proposals": props}


@app.post("/embed")
async def embed(image_id: int = Form(...), file: UploadFile = File(...)):
    from .segmenter import SEGMENTER
    img = _read_image(await file.read())
    try:
        return SEGMENTER.embed(image_id, img)
    except Exception as e:
        raise HTTPException(503, f"segmenter unavailable: {e}")


class SegmentReq(BaseModel):
    image_id: int
    points: list[list[float]] | None = None
    labels: list[int] | None = None
    box: list[float] | None = None


@app.post("/segment")
def segment(req: SegmentReq):
    from .segmenter import SEGMENTER
    if not SEGMENTER.is_embedded(req.image_id):
        raise HTTPException(409, "image not embedded; call /embed first")
    try:
        polys = SEGMENTER.segment(req.image_id, req.points, req.labels, req.box)
    except KeyError as e:
        raise HTTPException(409, str(e))
    except Exception as e:
        raise HTTPException(503, f"segment failed: {e}")
    return {"polygons": polys}


@app.get("/models")
def models():
    """Expose the active model versions (for the app's version selector)."""
    return {
        "detector": {"name": config.DETECTOR_NAME,
                     "weights": config.DETECTOR_WEIGHTS or "pretrained"},
        "sam": {"name": config.SAM_MODEL},
        "device": config.DEVICE,
    }
