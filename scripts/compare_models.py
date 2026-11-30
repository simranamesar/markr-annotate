#!/usr/bin/env python3
"""Detector architecture comparison on NEU-DET: Faster R-CNN vs RetinaNet.

Trains each architecture on the same split and reports mAP on the same holdout,
for the report's model-choice justification. (SAM variants are compared
separately by running eval/sam_noc.py with different MARKR_SAM_MODEL values,
e.g. facebook/sam-vit-base vs a MobileSAM ONNX/HF checkpoint.)

Usage:
    python scripts/compare_models.py --coco data/neu_det_coco/annotations.json \
        --images data/neu_det_coco/images --epochs 12 --archs faster_rcnn,retinanet
"""
import argparse
import csv
import time
from pathlib import Path

import torch
import det_common as dc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coco", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--archs", default="faster_rcnn,retinanet")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--holdout-frac", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="eval/results/model_comparison")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_ids, holdout_ids = dc.split_ids(args.coco, args.holdout_frac, args.seed)
    train_ds = dc.CocoDetDataset(args.coco, args.images, train_ids, train=True)
    hold_ds = dc.CocoDetDataset(args.coco, args.images, holdout_ids, train=False)
    names = train_ds.class_names

    rows = []
    for arch in [a.strip() for a in args.archs.split(",")]:
        print(f"\n== {arch} ==")
        t0 = time.time()
        model = dc.build_model(len(names), pretrained=True, arch=arch)
        # RetinaNet likes a smaller lr than Faster R-CNN
        lr = 0.005 if arch == "faster_rcnn" else 0.001
        dc.train(model, train_ds, device, epochs=args.epochs, lr=lr)
        train_s = time.time() - t0
        m = dc.evaluate_map(model, hold_ds, device, args.coco)
        n_params = sum(p.numel() for p in model.parameters()) / 1e6
        rows.append({"arch": arch, "mAP_50": round(m["mAP_50"], 4),
                     "mAP_50_95": round(m["mAP_50_95"], 4),
                     "params_M": round(n_params, 1),
                     "train_sec": round(train_s, 1)})
        print(f"  {arch}: mAP@0.5={m['mAP_50']:.3f} mAP@0.5:0.95={m['mAP_50_95']:.3f} "
              f"({n_params:.1f}M params, {train_s:.0f}s)")

    import os as _os; _os.makedirs(_os.path.dirname(args.out) or ".", exist_ok=True)
    with open(f"{args.out}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["arch", "mAP_50", "mAP_50_95", "params_M", "train_sec"])
        w.writeheader(); w.writerows(rows)
    print(f"\nwrote {args.out}.csv")
    print("\n| arch | mAP@0.5 | mAP@0.5:0.95 | params (M) | train (s) |")
    print("|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['arch']} | {r['mAP_50']} | {r['mAP_50_95']} | {r['params_M']} | {r['train_sec']} |")


if __name__ == "__main__":
    main()
