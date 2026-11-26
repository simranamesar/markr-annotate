"""Interactive click-to-mask with the Segment Anything Model (SAM).

SAM runs locally in our own code (Hugging Face weights). The heavy image
encoder runs once per image and the embedding is cached; each click then only
runs the light mask decoder (the documented `image_embeddings=` injection),
which keeps the interaction responsive. Masks are converted to polygons (our
own code) so they match the manual-polygon format.
"""
from __future__ import annotations
import threading
from collections import OrderedDict

import numpy as np

from . import config

_CACHE_MAX = 16  # most-recently-embedded images kept in memory


class SamSegmenter:
    def __init__(self):
        self._model = None
        self._processor = None
        self._lock = threading.Lock()
        self._cache: "OrderedDict[int, tuple]" = OrderedDict()  # image_id -> (embedding, PIL image)

    def _ensure(self):
        if self._model is not None:
            return
        with self._lock:
            if self._model is not None:
                return
            import torch
            from transformers import SamModel, SamProcessor
            self._torch = torch
            self._processor = SamProcessor.from_pretrained(config.SAM_MODEL)
            self._model = SamModel.from_pretrained(config.SAM_MODEL).to(config.DEVICE).eval()

    def embed(self, image_id: int, image) -> dict:
        """Compute and cache the image embedding. image: PIL.Image (RGB)."""
        self._ensure()
        torch = self._torch
        inputs = self._processor(image, return_tensors="pt").to(config.DEVICE)
        with torch.inference_mode():
            emb = self._model.get_image_embeddings(inputs["pixel_values"])
        self._cache[image_id] = (emb, image)
        self._cache.move_to_end(image_id)
        while len(self._cache) > _CACHE_MAX:
            self._cache.popitem(last=False)
        return {"embedded": image_id, "w": image.size[0], "h": image.size[1]}

    def is_embedded(self, image_id: int) -> bool:
        return image_id in self._cache

    def segment(self, image_id: int, points=None, labels=None, box=None) -> list[list[float]]:
        """Return polygon(s) for the best mask from the given prompt.

        points: [[x,y], ...] pixels; labels: 1 foreground / 0 background;
        box: [x, y, w, h] pixels.
        """
        if image_id not in self._cache:
            raise KeyError("image not embedded; call /embed first")
        torch = self._torch
        emb, image = self._cache[image_id]

        proc_kwargs = {"return_tensors": "pt"}
        if points:
            proc_kwargs["input_points"] = [[[float(p[0]), float(p[1])] for p in points]]
            proc_kwargs["input_labels"] = [[int(l) for l in (labels or [1] * len(points))]]
        if box:
            x, y, w, h = box
            proc_kwargs["input_boxes"] = [[[float(x), float(y), float(x + w), float(y + h)]]]

        inputs = self._processor(image, **proc_kwargs).to(config.DEVICE)
        # post_process needs these; the model forward does not accept them.
        orig_sizes = inputs.pop("original_sizes")
        reshaped_sizes = inputs.pop("reshaped_input_sizes")
        inputs.pop("pixel_values", None)

        with torch.inference_mode():
            outputs = self._model(**inputs, image_embeddings=emb, multimask_output=True)

        masks = self._processor.image_processor.post_process_masks(
            outputs.pred_masks.cpu(), orig_sizes.cpu(), reshaped_sizes.cpu()
        )[0][0]  # (num_masks, H, W) bool
        scores = outputs.iou_scores.cpu().numpy().reshape(-1)
        best = int(scores.argmax())
        mask = masks[best].numpy().astype("uint8")
        return mask_to_polygons(mask)


def mask_to_polygons(mask: np.ndarray, min_area: int = 20) -> list[list[float]]:
    """Binary mask -> list of flattened polygons, our own conversion via OpenCV."""
    import cv2
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polys: list[list[float]] = []
    for c in contours:
        if cv2.contourArea(c) < min_area:
            continue
        eps = 0.01 * cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, eps, True).reshape(-1, 2)
        if len(approx) >= 3:
            polys.append([round(float(v), 1) for v in approx.flatten()])
    return polys


SEGMENTER = SamSegmenter()
