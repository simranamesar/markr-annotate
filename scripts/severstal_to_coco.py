#!/usr/bin/env python3
"""Convert a subset of Severstal (Kaggle RLE masks) to a COCO file with polygon
masks, so the SAM mask-quality eval (`eval/sam_noc.py`) can run on it.

Severstal `train.csv` has columns ImageId, ClassId, EncodedPixels — a Kaggle
*column-major* RLE over 256x1600 images. We decode it, convert each defect mask
to polygons, and emit a small COCO file plus a copy of the images used.

Usage:
    python scripts/severstal_to_coco.py --csv train.csv --images train_images \
        --out data/severstal_coco --limit 60
    python eval/sam_noc.py --gt data/severstal_coco/annotations.json \
        --images data/severstal_coco/images --limit 50
"""
import argparse
import csv
import json
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np
import cv2

H, W = 256, 1600   # Severstal image size (height, width)


def rle_decode(rle: str, shape=(H, W)) -> np.ndarray:
    """Kaggle column-major RLE -> binary mask."""
    s = rle.split()
    starts = np.asarray(s[0::2], dtype=int) - 1
    lengths = np.asarray(s[1::2], dtype=int)
    flat = np.zeros(shape[0] * shape[1], dtype=np.uint8)
    for lo, ln in zip(starts, lengths):
        flat[lo:lo + ln] = 1
    return flat.reshape(shape, order="F")   # column-major


def mask_to_polys(mask: np.ndarray, min_area: int = 20) -> list[list[float]]:
    contours, _ = cv2.findContours(mask.astype("uint8"), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    polys = []
    for c in contours:
        if cv2.contourArea(c) < min_area:
            continue
        eps = 0.01 * cv2.arcLength(c, True)
        a = cv2.approxPolyDP(c, eps, True).reshape(-1)
        if len(a) >= 6:                       # at least 3 points
            polys.append([round(float(v), 1) for v in a])
    return polys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, help="Severstal train.csv")
    ap.add_argument("--images", required=True, help="train_images/ folder")
    ap.add_argument("--out", default="data/severstal_coco")
    ap.add_argument("--limit", type=int, default=60, help="max images to convert")
    args = ap.parse_args()

    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)

    by_img: "defaultdict[str, list]" = defaultdict(list)
    with open(args.csv, newline="") as f:
        for r in csv.DictReader(f):
            if r.get("EncodedPixels", "").strip():      # defect rows only
                by_img[r["ImageId"]].append(r)
    names = list(by_img)[: args.limit]

    images, annotations = [], []
    aid = 1
    for iid, name in enumerate(names, 1):
        src = Path(args.images) / name
        if not src.exists():
            continue
        shutil.copy(src, out / "images" / name)
        images.append({"id": iid, "file_name": name, "width": W, "height": H})
        for r in by_img[name]:
            m = rle_decode(r["EncodedPixels"])
            polys = mask_to_polys(m)
            if not polys:
                continue
            ys, xs = np.where(m)
            bbox = [float(xs.min()), float(ys.min()),
                    float(xs.max() - xs.min() + 1), float(ys.max() - ys.min() + 1)]
            annotations.append({"id": aid, "image_id": iid,
                                "category_id": int(r["ClassId"]),
                                "segmentation": polys, "bbox": bbox,
                                "area": float(m.sum()), "iscrowd": 0})
            aid += 1

    coco = {"info": {"description": "Severstal subset for SAM mask-quality eval"},
            "licenses": [], "images": images, "annotations": annotations,
            "categories": [{"id": i, "name": f"defect_{i}", "supercategory": ""} for i in range(1, 5)]}
    (out / "annotations.json").write_text(json.dumps(coco))
    print(f"wrote {out}/annotations.json: {len(images)} images, {len(annotations)} masks")
    print(f"\nNext: python eval/sam_noc.py --gt {out}/annotations.json "
          f"--images {out}/images --limit 50")


if __name__ == "__main__":
    main()
