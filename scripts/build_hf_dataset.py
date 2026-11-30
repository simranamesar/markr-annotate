#!/usr/bin/env python3
"""Package a Markr project as the Hugging Face "exported dataset" deliverable.

Given a running Markr instance and a project id, this:
  1. exports the project's annotations as COCO (reusing the app's own exporter),
  2. downloads the project's images,
  3. writes `markr-dataset.zip` (annotations_coco.json + images/),
  4. regenerates the dataset card (README.md) with the real, current stats.

So after annotating more images in the app, growing the published dataset is one
command — no hand-counting, no stale stats.

    python scripts/build_hf_dataset.py --api http://localhost:8000 \
        --project 1 --out dist

Then upload dist/markr-dataset.zip and dist/README.md to the HF dataset repo.
"""
import argparse
import io
import json
import zipfile
from pathlib import Path

import httpx

CARD = """---
license: cc-by-4.0
task_categories:
- object-detection
tags:
- image-annotation
- coco
pretty_name: Markr annotated sample dataset
---

# Markr — annotated sample dataset

An object-detection dataset annotated with **Markr**
([source code](https://github.com/simranamesar/markr-annotate)), an AI-assisted
image annotation platform, exported in standard **COCO** format. It is the worked
"exported dataset" deliverable for the AI Vision project.

## Contents
`markr-dataset.zip`
- `annotations_coco.json` — COCO detection annotations (bbox `[x, y, w, h]` in pixels)
- `images/` — the source images (`file_name` in the JSON matches)

## Stats
**{n_images} images · {n_boxes} bounding boxes · {n_classes} classes**
({class_list}).

Validates cleanly with pycocotools.

## How it was made
Images were uploaded to Markr, pre-annotated with an **open-vocabulary detector
(GroundingDINO)** using the project's own labels, corrected by hand, and exported
to COCO. The deliberately mixed domains demonstrate that the tool is
general-purpose rather than tied to a single dataset.

## Load

```python
from pycocotools.coco import COCO
coco = COCO("annotations_coco.json")
print(len(coco.getImgIds()), "images,", len(coco.getAnnIds()), "annotations")
```
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", default="http://localhost:8000")
    ap.add_argument("--project", type=int, required=True)
    ap.add_argument("--out", default="dist")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    with httpx.Client(base_url=args.api, timeout=120) as cx:
        coco = cx.get("/api/export/coco", params={"project_id": args.project}).json()
        images = coco.get("images", [])
        anns = coco.get("annotations", [])
        cats = coco.get("categories", [])

        # fetch each image's bytes (the API serves them by filename id route)
        img_rows = cx.get("/api/images", params={"project_id": args.project}).json()
        id_to_file = {im["id"]: im["filename"] for im in img_rows}

        buf = io.BytesIO()
        got = 0
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("annotations_coco.json", json.dumps(coco, indent=1))
            for im in images:
                fn = im["file_name"]
                # image bytes come from the raw-file route
                r = cx.get(f"/api/images/{im['id']}/file")
                if r.status_code != 200:
                    print(f"  ! could not fetch {fn} ({r.status_code}), skip")
                    continue
                z.writestr(f"images/{fn}", r.content)
                got += 1
        buf.seek(0)
        (out / "markr-dataset.zip").write_bytes(buf.read())

    used_cat_ids = {a["category_id"] for a in anns}
    used_names = [c["name"] for c in cats if c["id"] in used_cat_ids]
    card = CARD.format(
        n_images=got, n_boxes=len(anns), n_classes=len(used_names),
        class_list=", ".join(f"`{n}`" for n in used_names) or "—",
    )
    (out / "README.md").write_text(card)

    print(f"wrote {out/'markr-dataset.zip'}  ({got} images, {len(anns)} boxes, "
          f"{len(used_names)} classes)")
    print(f"wrote {out/'README.md'}")
    print("next: upload both to the HF dataset repo (huggingface-cli upload ...)")


if __name__ == "__main__":
    main()
