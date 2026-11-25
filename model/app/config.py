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

# Where downloaded weights are cached (mount this as a volume to avoid re-downloads).
WEIGHTS_DIR = os.getenv("MARKR_WEIGHTS_DIR", "/weights")
os.environ.setdefault("HF_HOME", WEIGHTS_DIR)
os.environ.setdefault("TORCH_HOME", WEIGHTS_DIR)
