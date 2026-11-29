"""Model-service configuration (all via env vars, for deployability)."""
import os
import torch


def pick_device() -> str:
    pref = os.getenv("MARKR_DEVICE", "auto").lower()
    if pref == "cpu":
        return "cpu"
    if pref in ("cuda", "gpu"):
        return "cuda" if torch.cuda.is_available() else "cpu"
    # auto
    return "cuda" if torch.cuda.is_available() else "cpu"


DEVICE = pick_device()

# Detector: torchvision model name or a path to a fine-tuned checkpoint.
DETECTOR_NAME = os.getenv("MARKR_DETECTOR", "fasterrcnn_coco")
DETECTOR_WEIGHTS = os.getenv("MARKR_DETECTOR_WEIGHTS", "")  # optional .pth for fine-tuned

# SAM: a Hugging Face SAM checkpoint. sam-vit-base is the small default;
# swap for slim-sam / MobileSAM-style repos on low-VRAM hardware.
SAM_MODEL = os.getenv("MARKR_SAM_MODEL", "facebook/sam-vit-base")

# Open-vocabulary detector (zero-shot boxes from text label prompts). This is
# the assist that generalises to new domains and new, user-defined classes.
# grounding-dino-tiny is CPU-friendly; swap to -base on a GPU for more accuracy.
OPEN_VOCAB_MODEL = os.getenv("MARKR_OPENVOCAB_MODEL", "IDEA-Research/grounding-dino-tiny")

# Where downloaded weights are cached. Only override the HF/torch cache when a
# writable dir is explicitly given (Docker sets MARKR_WEIGHTS_DIR=/weights, a
# mounted volume). On bare metal (Mac/datalab) leave it unset so HF/torch use
# their default ~/.cache, which is writable — forcing /weights there fails with
# a read-only-filesystem error.
WEIGHTS_DIR = os.getenv("MARKR_WEIGHTS_DIR", "")
if WEIGHTS_DIR:
    os.environ.setdefault("HF_HOME", WEIGHTS_DIR)
    os.environ.setdefault("TORCH_HOME", WEIGHTS_DIR)

# Directory scanned for fine-tuned *.pth checkpoints (the model registry).
REGISTRY_DIR = WEIGHTS_DIR or os.getenv("MARKR_REGISTRY_DIR", "weights")
