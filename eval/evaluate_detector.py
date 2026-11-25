#!/usr/bin/env python3
"""Detector quality: COCO mAP on a held-out set, via the running model service.

Runs /detect over each image, maps predicted class names to the ground-truth
COCO category ids, and scores with pycocotools (mAP@0.5 and mAP@0.5:0.95, plus
per-class AP). Reproducible evidence for the report's model-quality section.

Usage:
    # model service must be running (docker compose up, or make dev-model)
    python eval/evaluate_detector.py \
        --gt data/neu_det_coco/annotations.json \
        --images data/neu_det_coco/images \
        --model-url http://localhost:9000 --conf 0.05
"""
import argparse
import json
from pathlib import Path

import httpx
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True, help="COCO ground-truth json")
    ap.add_argument("--images", required=True)
    ap.add_argument("--model-url", default="http://localhost:9000")
    ap.add_argument("--conf", type=float, default=0.05)
    ap.add_argument("--out", default="eval_detector_results.json")
    args = ap.parse_args()

    gt = COCO(args.gt)
    name_to_cat = {c["name"]: c["id"] for c in gt.loadCats(gt.getCatIds())}
    fname_to_id = {im["file_name"]: im["id"] for im in gt.dataset["images"]}

    dets = []
    with httpx.Client(timeout=120) as cx:
        for fname, img_id in fname_to_id.items():
            p = Path(args.images) / fname
            if not p.exists():
                print(f"  ! missing {fname}"); continue
            r = cx.post(f"{args.model_url}/detect",
                        files={"file": (fname, p.read_bytes())},
                        data={"conf": str(args.conf)})
            r.raise_for_status()
            for pr in r.json()["proposals"]:
                cat = name_to_cat.get(pr["label"])
                if cat is None:         # class not in this GT taxonomy
                    continue
                dets.append({"image_id": img_id, "category_id": cat,
                             "bbox": [round(v, 2) for v in pr["bbox"]],
                             "score": pr["score"]})
    if not dets:
        raise SystemExit("No detections mapped to GT classes — check class names.")

    dt = gt.loadRes(dets)
    ev = COCOeval(gt, dt, "bbox")
    ev.evaluate(); ev.accumulate(); ev.summarize()
    result = {"mAP_50_95": float(ev.stats[0]), "mAP_50": float(ev.stats[1]),
              "mAP_75": float(ev.stats[2])}

    # per-class AP@0.5:0.95
    per_class = {}
    for i, cid in enumerate(gt.getCatIds()):
        ev_c = COCOeval(gt, dt, "bbox")
        ev_c.params.catIds = [cid]
        ev_c.evaluate(); ev_c.accumulate(); ev_c.summarize()
        per_class[gt.loadCats([cid])[0]["name"]] = float(ev_c.stats[0])
    result["per_class_AP"] = per_class

    Path(args.out).write_text(json.dumps(result, indent=2))
    print("\n== summary ==")
    print(f"mAP@0.5      {result['mAP_50']:.3f}")
    print(f"mAP@0.5:0.95 {result['mAP_50_95']:.3f}")
    for k, v in per_class.items():
        print(f"  {k:<18} {v:.3f}")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
