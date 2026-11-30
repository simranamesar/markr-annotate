#!/usr/bin/env python3
"""SAM click-to-mask quality: simulated-click NoC and mIoU (RITM protocol).

For each ground-truth mask: place the first click at the interior centre (the
max of the distance transform), then each next click at the centre of the
largest error region, up to 20 clicks. Report mIoU after 1/3/5 clicks and
NoC@0.85 / NoC@0.90 (clicks to reach that IoU). Needs no humans — the rigorous,
reproducible backbone of the mask evaluation.

Requires the model service running and a COCO GT file with polygon/RLE masks
(e.g. Severstal converted to COCO). The clicks are sent to /segment.

Usage:
    python eval/sam_noc.py --gt masks_coco.json --images imgs/ \
        --model-url http://localhost:9000 --max-clicks 20 --limit 100
"""
import argparse
import json

import numpy as np
import httpx
import cv2
from pycocotools.coco import COCO
from pycocotools import mask as maskutils


def iou(a, b):
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return inter / union if union else 0.0


def next_click(gt, pred):
    """Centre of the largest error region; returns (x, y, is_foreground)."""
    fn = np.logical_and(gt, np.logical_not(pred))   # missed foreground
    fp = np.logical_and(pred, np.logical_not(gt))   # false positive
    fn_d = cv2.distanceTransform(fn.astype("uint8"), cv2.DIST_L2, 5)
    fp_d = cv2.distanceTransform(fp.astype("uint8"), cv2.DIST_L2, 5)
    if fn_d.max() >= fp_d.max():
        y, x = np.unravel_index(fn_d.argmax(), fn_d.shape); return x, y, 1
    y, x = np.unravel_index(fp_d.argmax(), fp_d.shape); return x, y, 0


def poly_to_mask(polys, h, w):
    m = np.zeros((h, w), dtype="uint8")
    for poly in polys:
        pts = np.array(poly, dtype=np.int32).reshape(-1, 2)
        cv2.fillPoly(m, [pts], 1)
    return m.astype(bool)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--model-url", default="http://localhost:9000")
    ap.add_argument("--max-clicks", type=int, default=20)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    from pathlib import Path
    coco = COCO(args.gt)
    img_ids = coco.getImgIds()
    if args.limit:
        img_ids = img_ids[: args.limit]

    ious_at = {1: [], 3: [], 5: []}
    noc85, noc90, failures = [], [], 0
    n = 0
    with httpx.Client(timeout=120) as cx:
        for img_id in img_ids:
            im = coco.loadImgs(img_id)[0]
            H, W = im["height"], im["width"]
            p = Path(args.images) / im["file_name"]
            if not p.exists():
                continue
            # embed once per image
            cx.post(f"{args.model_url}/embed",
                    files={"file": (im["file_name"], p.read_bytes())},
                    data={"image_id": str(img_id)}).raise_for_status()

            for ann in coco.loadAnns(coco.getAnnIds(imgIds=img_id)):
                seg = ann.get("segmentation")
                if not seg:
                    continue
                if isinstance(seg, list):
                    gtm = poly_to_mask(seg, H, W)
                else:  # RLE
                    gtm = maskutils.decode(seg).astype(bool)
                if gtm.sum() < 20:
                    continue
                n += 1
                points, labels = [], []
                dt = cv2.distanceTransform(gtm.astype("uint8"), cv2.DIST_L2, 5)
                y, x = np.unravel_index(dt.argmax(), dt.shape)
                points.append([int(x), int(y)]); labels.append(1)
                reached85 = reached90 = None
                pred = np.zeros_like(gtm)
                for k in range(1, args.max_clicks + 1):
                    r = cx.post(f"{args.model_url}/segment",
                                json={"image_id": img_id, "points": points, "labels": labels})
                    polys = r.json()["polygons"]
                    pred = poly_to_mask(polys, H, W) if polys else pred
                    j = iou(gtm, pred)
                    if k in ious_at:
                        ious_at[k].append(j)
                    if reached85 is None and j >= 0.85:
                        reached85 = k
                    if reached90 is None and j >= 0.90:
                        reached90 = k
                    if reached90:
                        break
                    x, y, lab = next_click(gtm, pred)
                    points.append([int(x), int(y)]); labels.append(int(lab))
                noc85.append(reached85 or args.max_clicks)
                noc90.append(reached90 or args.max_clicks)
                if reached90 is None:
                    failures += 1

    def mean(xs): return float(np.mean(xs)) if xs else 0.0
    result = {
        "n_masks": n,
        "mIoU@1": mean(ious_at[1]), "mIoU@3": mean(ious_at[3]), "mIoU@5": mean(ious_at[5]),
        "NoC@0.85": mean(noc85), "NoC@0.90": mean(noc90),
        "failures@20": failures,
    }
    print(json.dumps(result, indent=2))
    import pathlib, os; os.makedirs("eval/results", exist_ok=True); pathlib.Path("eval/results/eval_sam_noc.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
