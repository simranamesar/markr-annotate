"""AI-assist interface (contract only; implementations live in the model service).

The app talks to one detector interface, so the model behind it is
replaceable: a torchvision Faster R-CNN (default), YOLO (only if approved),
or Grounding DINO can each implement `Detector`. This keeps the swap cheap
and keeps all model code out of the web app itself.

Phase 2 fills these in behind an HTTP model service:
    POST /detect   image            -> [Proposal, ...]
    POST /embed    image            -> cache SAM image embedding (per image id)
    POST /segment  image_id, prompt -> mask (polygon)
"""
from dataclasses import dataclass, field
from typing import Protocol


@dataclass
class Proposal:
    class_name: str
    bbox: list[float]            # [x, y, w, h] pixels
    score: float
    segmentation: list[list[float]] | None = None


@dataclass
class ClickPrompt:
    positive: list[list[float]] = field(default_factory=list)  # [[x,y], ...]
    negative: list[list[float]] = field(default_factory=list)
    box: list[float] | None = None                              # [x, y, w, h]


class Detector(Protocol):
    def predict(self, image_path: str, conf: float = 0.25) -> list[Proposal]:
        ...


class Segmenter(Protocol):
    def embed(self, image_id: int, image_path: str) -> None:
        ...

    def segment(self, image_id: int, prompt: ClickPrompt) -> list[list[float]]:
        """Return polygon(s) for the mask produced from the prompt."""
        ...
