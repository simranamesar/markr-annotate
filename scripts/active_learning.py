#!/usr/bin/env python3
"""Active learning: does labeling the most-uncertain images first beat random?

Pool-based experiment. Start from a small seed set; each round, train on the
labeled set, evaluate mAP on a fixed holdout, then add the next batch — chosen
either at random or by the current model's uncertainty (1 - mean top-k box
score). Two curves on the same holdout show whether uncertainty sampling reaches
the same mAP with fewer labels. Writes eval/results/active_learning.csv + .png.

Usage:
    python scripts/active_learning.py --coco data/neu_det_coco/annotations.json \
        --images data/neu_det_coco/images --seed-size 20 --batch 20 --rounds 4 --epochs 8
"""
import argparse
import csv
import random
from pathlib import Path

import torch
import det_common as dc


def run_strategy(strategy, coco, images, pool, seed_ids, holdout_ds, device,
                 batch, rounds, epochs, names, seed):
    labeled = list(seed_ids)
    remaining = [i for i in pool if i not in set(labeled)]
    rng = random.Random(seed)
    rows = []
    for r in range(rounds + 1):
        ds = dc.CocoDetDataset(coco, images, labeled, train=True)
        model = dc.build_model(len(names), pretrained=True)
        dc.train(model, ds, device, epochs=epochs, log=lambda *_: None)
        m = dc.evaluate_map(model, holdout_ds, device, coco)
        rows.append({"strategy": strategy, "round": r, "n_labeled": len(labeled),
                     "mAP_50": round(m["mAP_50"], 4)})
        print(f"  [{strategy}] round {r}: n={len(labeled)} mAP@0.5={m['mAP_50']:.3f}")
        if r == rounds or not remaining:
            break
        if strategy == "uncertainty":
            pool_ds = dc.CocoDetDataset(coco, images, remaining, train=False)
            unc = dc.image_uncertainty(model, pool_ds, device)
            remaining.sort(key=lambda i: unc.get(i, 1.0), reverse=True)  # most uncertain first
            pick = remaining[:batch]
        else:
            pick = rng.sample(remaining, min(batch, len(remaining)))
        labeled += pick
        remaining = [i for i in remaining if i not in set(pick)]
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coco", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--seed-size", type=int, default=20)
    ap.add_argument("--batch", type=int, default=20)
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--holdout-frac", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="eval/results/active_learning")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_ids, holdout_ids = dc.split_ids(args.coco, args.holdout_frac, args.seed)
    holdout_ds = dc.CocoDetDataset(args.coco, args.images, holdout_ids, train=False)
    names = holdout_ds.class_names

    rng = random.Random(args.seed)
    seed_ids = rng.sample(train_ids, min(args.seed_size, len(train_ids)))

    all_rows = []
    for strat in ("random", "uncertainty"):
        print(f"\n== strategy: {strat} ==")
        all_rows += run_strategy(strat, args.coco, args.images, train_ids, seed_ids,
                                 holdout_ds, device, args.batch, args.rounds,
                                 args.epochs, names, args.seed)

    import os as _os; _os.makedirs(_os.path.dirname(args.out) or ".", exist_ok=True)
    with open(f"{args.out}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["strategy", "round", "n_labeled", "mAP_50"])
        w.writeheader(); w.writerows(all_rows)
    print(f"\nwrote {args.out}.csv")

    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.figure(figsize=(6, 4))
        for strat, mark in (("random", "o--"), ("uncertainty", "s-")):
            pts = [(r["n_labeled"], r["mAP_50"]) for r in all_rows if r["strategy"] == strat]
            plt.plot([p[0] for p in pts], [p[1] for p in pts], mark, label=strat)
        plt.xlabel("labeled images"); plt.ylabel("mAP@0.5 on fixed holdout")
        plt.title("Active learning: uncertainty vs random sampling")
        plt.legend(); plt.grid(alpha=.3); plt.tight_layout()
        plt.savefig(f"{args.out}.png", dpi=130)
        print(f"wrote {args.out}.png")
    except ImportError:
        print("(install matplotlib for the plot)")


if __name__ == "__main__":
    main()
