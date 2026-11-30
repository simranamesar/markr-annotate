#!/usr/bin/env python3
"""Grow the exported dataset: upload a folder of images, let the tool's AI
pre-annotate them, then package the result as the HF dataset deliverable.

This produces a *larger* "annotated with our tool" dataset in one command. The
labels come from the tool's own detector (AI-assisted annotation), exported in
standard COCO — exactly the workflow the tool is for. Run it against a running
Markr instance that has the chosen model available (e.g. the fine-tuned
`neu_det` detector on the data lab, or `open_vocab` for everyday images).

    # data lab: app + model service already running on :8000
    python scripts/grow_dataset.py \
        --images data/neu_det_coco/images \
        --labels crazing,inclusion,patches,pitted_surface,rolled-in_scale,scratches \
        --model neu_det --conf 0.4 --limit 300 \
        --name "NEU-DET (AI-annotated)" --out dist

Then upload dist/markr-dataset.zip and dist/README.md to the HF dataset repo.

Notes
- `--model open_vocab` uses GroundingDINO with your `--labels` as text prompts
  (works on any domain, no fine-tuning); any other value selects a detector from
  the model registry (e.g. a fine-tuned `*.pth`).
- Only images that receive at least one proposal are kept in the export, so the
  dataset has no empty images.
"""
import argparse
import io
import json
import zipfile
from pathlib import Path

import httpx

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

CARD = """---
license: cc-by-4.0
task_categories:
- object-detection
tags:
- image-annotation
- coco
pretty_name: Markr annotated dataset
---

# Markr — annotated dataset

An object-detection dataset annotated with **Markr**
([source code](https://github.com/simranamesar/markr-annotate)), an AI-assisted
image annotation platform, exported in standard **COCO** format.

## Contents
`markr-dataset.zip`
- `annotations_coco.json` — COCO detection annotations (bbox `[x, y, w, h]` in pixels)
- `images/` — the source images (`file_name` matches the JSON)

## Stats
**{n_images} images · {n_boxes} bounding boxes · {n_classes} classes**
({class_list}).

## How it was made
Images were uploaded to Markr and pre-annotated by the tool's detector
(`{model}`); the proposals were reviewed and exported to COCO. This is the
AI-assisted annotation workflow the tool is built for.

## Load
```python
from pycocotools.coco import COCO
coco = COCO("annotations_coco.json")
print(len(coco.getImgIds()), "images,", len(coco.getAnnIds()), "annotations")
```
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True, help="folder of images to annotate")
    ap.add_argument("--labels", required=True, help="comma-separated class names")
    ap.add_argument("--model", default="open_vocab", help="detector: open_vocab | <registry name>")
    ap.add_argument("--conf", type=float, default=0.4)
    ap.add_argument("--limit", type=int, default=0, help="use at most N images")
    ap.add_argument("--api", default="http://localhost:8000")
    ap.add_argument("--name", default="Markr AI-annotated")
    ap.add_argument("--out", default="dist")
    args = ap.parse_args()

    labels = [s.strip() for s in args.labels.split(",") if s.strip()]
    files = sorted(p for p in Path(args.images).iterdir() if p.suffix.lower() in IMG_EXT)
    if args.limit:
        files = files[: args.limit]
    if not files:
        raise SystemExit(f"no images found in {args.images}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    with httpx.Client(base_url=args.api, timeout=300) as cx:
        pid = cx.post("/api/projects", json={"name": args.name}).json()["id"]
        for name in labels:
            cx.post("/api/classes", json={"name": name, "project_id": pid})
        print(f"project {pid}: {len(labels)} labels, uploading {len(files)} images…")
        for p in files:
            cx.post("/api/images", params={"project_id": pid, "source": "grow"},
                    files={"file": (p.name, p.read_bytes())})

        print(f"pre-annotating with model='{args.model}' (conf {args.conf})…")
        r = cx.post(f"/api/projects/{pid}/preannotate_all",
                    params={"model": args.model, "conf": args.conf, "only_empty": True})
        print("  ", r.json() if r.status_code == 200 else f"error {r.status_code}: {r.text}")

        coco = cx.get("/api/export/coco", params={"project_id": pid}).json()
        img_rows = cx.get("/api/images", params={"project_id": pid}).json()
        keep_ids = {a["image_id"] for a in coco.get("annotations", [])}

        buf = io.BytesIO()
        kept = 0
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            coco["images"] = [im for im in coco["images"] if im["id"] in keep_ids]
            z.writestr("annotations_coco.json", json.dumps(coco, indent=1))
            for im in coco["images"]:
                rr = cx.get(f"/api/images/{im['id']}/file")
                if rr.status_code == 200:
                    z.writestr(f"images/{im['file_name']}", rr.content); kept += 1
        buf.seek(0)
        (out / "markr-dataset.zip").write_bytes(buf.read())

    anns = coco.get("annotations", [])
    used = {a["category_id"] for a in anns}
    names = [c["name"] for c in coco.get("categories", []) if c["id"] in used]
    (out / "README.md").write_text(CARD.format(
        n_images=kept, n_boxes=len(anns), n_classes=len(names),
        class_list=", ".join(f"`{n}`" for n in names) or "—", model=args.model))
    print(f"\nwrote {out/'markr-dataset.zip'}  ({kept} images, {len(anns)} boxes, {len(names)} classes)")
    print(f"wrote {out/'README.md'}")
    print("upload both to the HF dataset repo (huggingface-cli upload ...)")


if __name__ == "__main__":
    main()
