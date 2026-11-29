"""Markr model service: detector proposals + SAM click-to-mask.

Separate from the API service so the heavy GPU dependencies (torch, transformers)
are isolated and the app keeps working (manual mode) even if this service is down.
Models load lazily, so /health is up immediately and the first /detect or /embed
triggers the (cached) weight download.
"""
import io
import json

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
async def detect(file: UploadFile = File(...), conf: float = Form(0.5),
                 model: str = Form("coco")):
    from .detector import get_detector
    img = _read_image(await file.read())
    try:
        det = get_detector(model)
    except KeyError as e:
        raise HTTPException(404, str(e))
    try:
        props = [p.__dict__ for p in det.predict(img, conf=conf)]
    except Exception as e:  # weights missing / OOM / etc. -> clear 503
        raise HTTPException(503, f"detector unavailable: {e}")
    return {"proposals": props, "model": model}


@app.post("/detect_open")
async def detect_open(file: UploadFile = File(...), labels: str = Form(...),
                      conf: float = Form(0.3)):
    """Open-vocabulary detection. `labels` is a JSON array (or comma list) of
    the caller's class names, used as zero-shot text prompts."""
    from .open_vocab import OPEN_VOCAB
    img = _read_image(await file.read())
    try:
        label_list = json.loads(labels) if labels.strip().startswith("[") \
            else [s.strip() for s in labels.split(",") if s.strip()]
    except Exception:
        raise HTTPException(400, "labels must be a JSON array or comma-separated list")
    try:
        props = OPEN_VOCAB.detect(img, label_list, conf=conf)
    except Exception as e:
        raise HTTPException(503, f"open-vocab detector unavailable: {e}")
    return {"proposals": props, "model": "grounding_dino"}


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
    """List detector models the service can serve (for the app's model selector)."""
    from .detector import available_models
    return {
        "detectors": available_models(),
        "open_vocab": config.OPEN_VOCAB_MODEL,
        "sam": config.SAM_MODEL,
        "device": config.DEVICE,
    }
