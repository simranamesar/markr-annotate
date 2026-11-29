"""Open-vocabulary detection with GroundingDINO (local Hugging Face weights).

Unlike the torchvision detectors (fixed COCO classes) or a fine-tuned head
(one dataset), this model takes the *caller's own label names* as a text prompt
and proposes boxes for them zero-shot, on any image domain. That is what makes
Markr's AI assistance generalise to new image types and new, user-defined
classes — the key scope requirement for a general-purpose annotation tool.

The model is downloaded once and run entirely in our own code (no hosted API).
Loaded lazily so /health stays instant and the first call triggers the cached
download.
"""
from __future__ import annotations
import threading

from . import config


class OpenVocabDetector:
    def __init__(self):
        self._model = None
        self._processor = None
        self._torch = None
        self._lock = threading.Lock()

    def _ensure(self):
        if self._model is not None:
            return
        with self._lock:
            if self._model is not None:
                return
            import torch
            from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
            self._torch = torch
            self._processor = AutoProcessor.from_pretrained(config.OPEN_VOCAB_MODEL)
            self._model = (
                AutoModelForZeroShotObjectDetection
                .from_pretrained(config.OPEN_VOCAB_MODEL)
                .to(config.DEVICE)
                .eval()
            )

    @staticmethod
    def _build_prompt(labels: list[str]) -> list[str]:
        # GroundingDINO expects lowercase phrases each ended by a period.
        return [l.strip().lower() for l in labels if l.strip()]

    def detect(self, image, labels: list[str], conf: float = 0.3,
               text_threshold: float = 0.25) -> list[dict]:
        """Return [{label, score, bbox:[x,y,w,h]}] for the given label prompts.

        Detected phrases are mapped back to the exact caller label they matched,
        so the stored annotation carries the user's class name verbatim.
        """
        self._ensure()
        torch = self._torch
        prompts = self._build_prompt(labels)
        if not prompts:
            return []
        text = ". ".join(prompts) + "."
        inputs = self._processor(images=image, text=text, return_tensors="pt").to(config.DEVICE)
        with torch.inference_mode():
            outputs = self._model(**inputs)

        target_sizes = [(image.size[1], image.size[0])]  # (h, w)
        # The post-processor signature changed across transformers versions.
        try:
            results = self._processor.post_process_grounded_object_detection(
                outputs, inputs["input_ids"],
                box_threshold=conf, text_threshold=text_threshold,
                target_sizes=target_sizes,
            )
        except TypeError:
            results = self._processor.post_process_grounded_object_detection(
                outputs, threshold=conf, text_threshold=text_threshold,
                target_sizes=target_sizes,
            )
        res = results[0]
        phrases = res.get("text_labels", res.get("labels", []))
        props: list[dict] = []
        for box, score, phrase in zip(res["boxes"], res["scores"], phrases):
            x1, y1, x2, y2 = [float(v) for v in box]
            label = self._match_label(str(phrase), labels)
            props.append({
                "label": label,
                "score": round(float(score), 4),
                "bbox": [x1, y1, x2 - x1, y2 - y1],
            })
        return props

    @staticmethod
    def _match_label(phrase: str, labels: list[str]) -> str:
        """GroundingDINO can return a sub/super-string of the prompt phrase;
        snap it back to the caller's exact label."""
        p = phrase.strip().lower()
        for l in labels:
            if l.strip().lower() == p:
                return l
        for l in labels:
            ll = l.strip().lower()
            if ll and (ll in p or p in ll):
                return l
        return phrase


OPEN_VOCAB = OpenVocabDetector()
