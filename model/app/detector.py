"""Box-proposal detectors behind a swappable registry.

"coco": torchvision Faster R-CNN (COCO-pretrained). Any `<name>.pth` in the
registry dir (or MARKR_DETECTOR_WEIGHTS as "finetuned") is a fine-tuned model
saved by scripts/train_detector.py as {"model":..., "class_names":[...]}. The
app's model selector / use-case presets pick one by name at request time.
"""
from __future__ import annotations
import threading
from dataclasses import dataclass
from pathlib import Path

import torch

from . import config
from .coco_labels import COCO_INSTANCE_CATEGORY_NAMES


@dataclass
class Proposal:
    label: str
    score: float
    bbox: list[float]  # [x, y, w, h] pixels


class TorchvisionDetector:
    """One Faster R-CNN (pretrained COCO, or a fine-tuned checkpoint). Lazy-loaded."""

    def __init__(self, weights_path: str | None = None):
        self.weights_path = weights_path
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
            from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
            if self.weights_path:
                ckpt = torch.load(self.weights_path, map_location="cpu")
                names = ckpt.get("class_names") or []
                model = fasterrcnn_resnet50_fpn(weights=None, weights_backbone=None)
                in_feat = model.roi_heads.box_predictor.cls_score.in_features
                model.roi_heads.box_predictor = FastRCNNPredictor(in_feat, len(names) + 1)
                model.load_state_dict(ckpt["model"])
                self._names = ["__background__"] + list(names)
            else:
                model = fasterrcnn_resnet50_fpn(weights=FasterRCNN_ResNet50_FPN_Weights.DEFAULT)
                self._names = COCO_INSTANCE_CATEGORY_NAMES
            model.eval().to(config.DEVICE)
            self._model = model

    @torch.inference_mode()
    def predict(self, image, conf: float = 0.5) -> list[Proposal]:
        self._ensure()
        import torchvision.transforms.functional as F
        t = F.to_tensor(image).to(config.DEVICE)
        out = self._model([t])[0]
        props: list[Proposal] = []
        for box, label, score in zip(out["boxes"], out["labels"], out["scores"]):
            s = float(score)
            if s < conf:
                continue
            idx = int(label)
            name = self._names[idx] if idx < len(self._names) else str(idx)
            if name in ("__background__", "N/A"):
                continue
            x1, y1, x2, y2 = [float(v) for v in box]
            props.append(Proposal(name, round(s, 4), [x1, y1, x2 - x1, y2 - y1]))
        return props


# ---- registry ----
_REGISTRY: dict[str, TorchvisionDetector] = {}
_REG_LOCK = threading.Lock()


def available_models() -> list[str]:
    names = ["coco"]
    d = Path(config.REGISTRY_DIR)
    if d.is_dir():
        names += [p.stem for p in sorted(d.glob("*.pth"))]
    if config.DETECTOR_WEIGHTS:
        names.append("finetuned")
    return list(dict.fromkeys(names))


def get_detector(name: str = "coco") -> TorchvisionDetector:
    with _REG_LOCK:
        if name not in _REGISTRY:
            if name == "coco":
                wp = None
            elif name == "finetuned" and config.DETECTOR_WEIGHTS:
                wp = config.DETECTOR_WEIGHTS
            else:
                cand = Path(config.REGISTRY_DIR) / f"{name}.pth"
                if not cand.exists():
                    raise KeyError(f"unknown model '{name}'")
                wp = str(cand)
            _REGISTRY[name] = TorchvisionDetector(wp)
        return _REGISTRY[name]
