#!/usr/bin/env python3
"""Load a COCO dataset (images + boxes/masks) into a running Markr instance.

Uploads each image, ensures its classes exist, and creates the annotations as
confirmed ground-truth (source='manual', so they read as human labels — use this
for seeding the hold-out / evaluation set, not as model proposals).

Usage:
    python scripts/load_dataset.py \
        --coco data/neu_det_coco/annotations.json \
        --images data/neu_det_coco/images \
        --api http://localhost:8000 --source neu_det --split holdout
"""
import argparse
import json
from pathlib import Path

import httpx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coco", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--api", default="http://localhost:8000")
    ap.add_argument("--source", default="import")
    ap.add_argument("--split", default="pool")
    ap.add_argument("--limit", type=int, default=0, help="load at most N images")
    args = ap.parse_args()

    coco = json.loads(Path(args.coco).read_text())
    cats = {c["id"]: c["name"] for c in coco["categories"]}
    anns_by_img = {}
    for a in coco["annotations"]:
        anns_by_img.setdefault(a["image_id"], []).append(a)

    with httpx.Client(base_url=args.api, timeout=60) as cx:
        # ensure classes exist, map name -> markr class id
        existing = {c["name"]: c["id"] for c in cx.get("/api/classes").json()}
        for name in cats.values():
            if name not in existing:
                r = cx.post("/api/classes", json={"name": name})
                if r.status_code == 200:
                    existing[name] = r.json()["id"]
        existing = {c["name"]: c["id"] for c in cx.get("/api/classes").json()}

        imgs = coco["images"]
        if args.limit:
            imgs = imgs[: args.limit]
        for im in imgs:
            p = Path(args.images) / im["file_name"]
            if not p.exists():
                print(f"  ! missing {p}, skip"); continue
            up = cx.post("/api/images",
                         params={"source": args.source, "split": args.split},
                         files={"file": (im["file_name"], p.read_bytes())})
            new_id = up.json()["id"]
            for a in anns_by_img.get(im["id"], []):
                seg = a.get("segmentation") or None
                if isinstance(seg, dict):      # RLE -> skip (boxes only here)
                    seg = None
                cx.post(f"/api/images/{new_id}/annotations", json={
                    "class_id": existing[cats[a["category_id"]]],
                    "bbox": a["bbox"], "segmentation": seg,
                    "source": "manual", "status": "confirmed"})
            print(f"  loaded {im['file_name']} ({len(anns_by_img.get(im['id'], []))} anns)")
    print("done")


if __name__ == "__main__":
    main()
