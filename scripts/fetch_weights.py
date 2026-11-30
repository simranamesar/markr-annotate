#!/usr/bin/env python3
"""Download the fine-tuned detector checkpoint into ./weights/ for Docker.

The weights are not committed to Git (`*.pth` is gitignored, as model binaries
should be), and docker-compose mounts the repo's `./weights` directory into the
model service at `/weights`, which the detector registry scans. So a fresh clone
needs this one step before `docker compose up` to make the `neu_det` detector
available:

    python scripts/fetch_weights.py

It downloads from the published Hugging Face model repo using only the standard
library (no extra dependencies).
"""
import sys
import urllib.request
from pathlib import Path

HF_REPO = "samesar/markr-neu-det-detector"
HF_FILE = "weights/neu_det.pth"
URL = f"https://huggingface.co/{HF_REPO}/resolve/main/{HF_FILE}?download=true"
DEST = Path(__file__).resolve().parent.parent / "weights" / "neu_det.pth"


def main() -> int:
    DEST.parent.mkdir(parents=True, exist_ok=True)
    if DEST.exists() and DEST.stat().st_size > 0:
        print(f"already present: {DEST} ({DEST.stat().st_size/1e6:.0f} MB)")
        return 0
    print(f"downloading {URL}\n  -> {DEST}")
    try:
        with urllib.request.urlopen(URL) as r, open(DEST, "wb") as f:
            total = int(r.headers.get("Content-Length", 0))
            read = 0
            while chunk := r.read(1 << 20):
                f.write(chunk); read += len(chunk)
                if total:
                    print(f"\r  {read/1e6:6.1f} / {total/1e6:.1f} MB", end="")
            print()
    except Exception as e:
        print(f"download failed: {e}\n"
              f"Fetch it manually from https://huggingface.co/{HF_REPO} "
              f"and place it at {DEST}", file=sys.stderr)
        return 1
    print(f"done: {DEST} ({DEST.stat().st_size/1e6:.0f} MB)")
    print("now run:  docker compose up --build   (the model selector will list 'neu_det')")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
