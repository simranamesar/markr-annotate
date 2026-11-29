"""Client the API service uses to reach the model service over HTTP.

Kept thin and failure-tolerant: if the model service is unreachable, assist
endpoints return a clear 503 and the app stays fully usable in manual mode.
"""
import os
import httpx

MODEL_URL = os.getenv("MARKR_MODEL_URL", "http://localhost:9000")
TIMEOUT = float(os.getenv("MARKR_MODEL_TIMEOUT", "60"))


class ModelUnavailable(Exception):
    pass


def health() -> dict:
    try:
        r = httpx.get(f"{MODEL_URL}/health", timeout=5)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        raise ModelUnavailable(str(e))


def models() -> dict:
    try:
        r = httpx.get(f"{MODEL_URL}/models", timeout=5)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        raise ModelUnavailable(str(e))


def detect(image_bytes: bytes, filename: str, conf: float, model: str = "coco") -> list[dict]:
    try:
        r = httpx.post(
            f"{MODEL_URL}/detect",
            files={"file": (filename, image_bytes)},
            data={"conf": str(conf), "model": model},
            timeout=TIMEOUT,
        )
        r.raise_for_status()
        return r.json()["proposals"]
    except httpx.HTTPStatusError as e:
        raise ModelUnavailable(e.response.text)
    except Exception as e:
        raise ModelUnavailable(str(e))


def detect_open(image_bytes: bytes, filename: str, labels: list[str], conf: float) -> list[dict]:
    """Open-vocabulary detection: the labels are sent as text prompts, so the
    model proposes boxes for the caller's own classes on any image domain."""
    import json as _json
    try:
        r = httpx.post(
            f"{MODEL_URL}/detect_open",
            files={"file": (filename, image_bytes)},
            data={"labels": _json.dumps(labels), "conf": str(conf)},
            timeout=TIMEOUT,
        )
        r.raise_for_status()
        return r.json()["proposals"]
    except httpx.HTTPStatusError as e:
        raise ModelUnavailable(e.response.text)
    except Exception as e:
        raise ModelUnavailable(str(e))


def embed(image_id: int, image_bytes: bytes, filename: str) -> dict:
    try:
        r = httpx.post(
            f"{MODEL_URL}/embed",
            files={"file": (filename, image_bytes)},
            data={"image_id": str(image_id)},
            timeout=TIMEOUT,
        )
        r.raise_for_status()
        return r.json()
    except httpx.HTTPStatusError as e:
        raise ModelUnavailable(e.response.text)
    except Exception as e:
        raise ModelUnavailable(str(e))


def segment(image_id: int, points=None, labels=None, box=None) -> list[list[float]]:
    try:
        r = httpx.post(
            f"{MODEL_URL}/segment",
            json={"image_id": image_id, "points": points, "labels": labels, "box": box},
            timeout=TIMEOUT,
        )
        r.raise_for_status()
        return r.json()["polygons"]
    except httpx.HTTPStatusError as e:
        raise ModelUnavailable(e.response.text)
    except Exception as e:
        raise ModelUnavailable(str(e))
