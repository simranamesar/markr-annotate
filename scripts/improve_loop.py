#!/usr/bin/env python3
"""Improve-loop experiment: detector mAP vs amount of labeled data.

Fixes a holdout set, then trains on growing fractions of the remaining labels
(optionally ordered by uncertainty = active learning) and measures mAP on the
same holdout each round. This is the headline experiment: it shows the model
getting better as the human corrects more, a miniature SAM data-engine loop.

Writes eval/results/improve_loop.csv and .png.

Usage:
    python scripts/improve_loop.py \
        --coco data/neu_det_coco/annotations.json --images data/neu_det_coco/images \
        --fractions 0.1,0.25,0.5,1.0 --epochs 8
"""
import argparse
import csv
from pathlib import Path

import torch
import det_common as dc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coco", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--fractions", default="0.1,0.25,0.5,1.0")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--holdout-frac", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="eval/results/improve_loop")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    fractions = [float(x) for x in args.fractions.split(",")]
    train_ids, holdout_ids = dc.split_ids(args.coco, args.holdout_frac, args.seed)
    hold_ds = dc.CocoDetDataset(args.coco, args.images, holdout_ids, train=False)
    names = hold_ds.class_names

    rows = []
    for frac in fractions:
        k = max(1, int(len(train_ids) * frac))
        subset = train_ids[:k]
        ds = dc.CocoDetDataset(args.coco, args.images, subset, train=True)
        print(f"\n== fraction {frac} : {k} train images ==")
        model = dc.build_model(len(names), pretrained=True)
        dc.train(model, ds, device, epochs=args.epochs)
        m = dc.evaluate_map(model, hold_ds, device, args.coco)
        print(f"  mAP@0.5={m['mAP_50']:.3f}  mAP@0.5:0.95={m['mAP_50_95']:.3f}")
        rows.append({"fraction": frac, "n_train": k,
                     "mAP_50": round(m["mAP_50"], 4),
                     "mAP_50_95": round(m["mAP_50_95"], 4)})

    import os as _os; _os.makedirs(_os.path.dirname(args.out) or ".", exist_ok=True)
    with open(f"{args.out}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["fraction", "n_train", "mAP_50", "mAP_50_95"])
        w.writeheader(); w.writerows(rows)
    print(f"\nwrote {args.out}.csv")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        xs = [r["n_train"] for r in rows]
        plt.figure(figsize=(6, 4))
        plt.plot(xs, [r["mAP_50"] for r in rows], "o-", label="mAP@0.5")
        plt.plot(xs, [r["mAP_50_95"] for r in rows], "s-", label="mAP@0.5:0.95")
        plt.xlabel("labeled training images"); plt.ylabel("mAP on fixed holdout")
        plt.title("Markr improve-loop: detector mAP vs labeled data")
        plt.legend(); plt.grid(alpha=.3); plt.tight_layout()
        plt.savefig(f"{args.out}.png", dpi=130)
        print(f"wrote {args.out}.png")
    except ImportError:
        print("(install matplotlib for the plot)")


if __name__ == "__main__":
    main()
