"""Box-proposal detector behind a swappable interface.

Default: torchvision Faster R-CNN (COCO-pretrained) — clearly allowed under the
course rule (a library + pretrained weights, run in our own code). A fine-tuned
checkpoint can be loaded by setting MARKR_DETECTOR_WEIGHTS, which is how the
improve-loop feeds corrected labels back into the app.
"""
from __future__ import annotations
import threading
from dataclasses import dataclass, asdict

import torch

from . import config
from .coco_labels import COCO_INSTANCE_CATEGORY_NAMES


@dataclass
class Proposal:
    label: str
    score: float
    bbox: list[float]  # [x, y, w, h] pixels


class TorchvisionDetector:
    """Lazy-loaded so the service boots before weights are present."""

    def __init__(self):
        self._model = None
        self._lock = threading.Lock()
        self._names = COCO_INSTANCE_CATEGORY_NAMES

    def _ensure(self):
        if self._model is not None:
            return
        with self._lock:
            if self._model is not None:
                return
            from torchvision.models.detection import (
                fasterrcnn_resnet50_fpn, FasterRCNN_ResNet50_FPN_Weights)
            weights = FasterRCNN_ResNet50_FPN_Weights.DEFAULT
            model = fasterrcnn_resnet50_fpn(weights=weights)
            # Optional fine-tuned checkpoint (improve-loop output).
            if config.DETECTOR_WEIGHTS:
                state = torch.load(config.DETECTOR_WEIGHTS, map_location="cpu")
                state = state.get("model", state)
                model.load_state_dict(state)
                # a fine-tuned head may have custom classes; names come from the ckpt
                self._names = state.get("class_names", self._names) \
                    if isinstance(state, dict) else self._names
            model.eval().to(config.DEVICE)
            self._model = model

    @torch.inference_mode()
    def predict(self, image, conf: float = 0.5) -> list[Proposal]:
        """image: a PIL.Image (RGB). Returns proposals above `conf`."""
        self._ensure()
        import torchvision.transforms.functional as F
        t = F.to_tensor(image).to(config.DEVICE)
        out = self._model([t])[0]
        props: list[Proposal] = []
        for box, label, score in zip(out["boxes"], out["labels"], out["scores"]):
            s = float(score)
            if s < conf:
                continue
            x1, y1, x2, y2 = [float(v) for v in box]
            name = self._names[int(label)] if int(label) < len(self._names) else str(int(label))
            props.append(Proposal(name, round(s, 4), [x1, y1, x2 - x1, y2 - y1]))
        return props


DETECTOR = TorchvisionDetector()
