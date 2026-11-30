#!/usr/bin/env python3
"""Per-class AP for a fine-tuned detector checkpoint.

Overall mAP hides which classes the model is good or bad at. This breaks the
same COCO evaluation down per category (AP@0.5 and AP@0.5:0.95) on the holdout
split, so the report can say *which* defects are hard and why.

Reuses the exact dataset/split/model code from det_common, so the numbers line
up with train_detector.py.

Usage:
    python scripts/per_class_ap.py \
        --coco data/neu_det/annotations.json --images data/neu_det/images \
        --weights weights/neu_det.pth [--holdout-frac 0.2 --seed 0 --csv eval/per_class_ap.csv]
"""
import argparse
import contextlib
import io

import numpy as np
import torch

import det_common as dc


def per_class_table(coco_json, images_dir, weights, holdout_frac, seed):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(weights, map_location="cpu")
    class_names = ckpt.get("class_names")
    if class_names is None:
        raise SystemExit("checkpoint has no class_names; was it saved by train_detector.py?")

    _, hold_ids = dc.split_ids(coco_json, holdout_frac=holdout_frac, seed=seed)
    ds = dc.CocoDetDataset(coco_json, images_dir, image_ids=hold_ids)

    model = dc.build_model(len(class_names), pretrained=False)
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()

    idx_to_cat = {v: k for k, v in ds._cat_to_idx.items()}
    loader = torch.utils.data.DataLoader(ds, batch_size=1, collate_fn=dc.collate)
    dets = []
    with torch.no_grad():
        for imgs, targets in loader:
            out = model([imgs[0].to(device)])[0]
            img_id = int(targets[0]["image_id"])
            for b, l, s in zip(out["boxes"].cpu(), out["labels"].cpu(), out["scores"].cpu()):
                x1, y1, x2, y2 = [float(v) for v in b]
                dets.append({"image_id": img_id, "category_id": idx_to_cat.get(int(l), int(l)),
                             "bbox": [x1, y1, x2 - x1, y2 - y1], "score": float(s)})

    gt = COCO(coco_json)
    if not dets:
        raise SystemExit("model produced no detections on the holdout set.")
    with contextlib.redirect_stdout(io.StringIO()):
        dt = gt.loadRes(dets)
        ev = COCOeval(gt, dt, "bbox")
        ev.params.imgIds = [int(ds._imgs[i]["id"]) for i in ds.ids]
        ev.evaluate(); ev.accumulate()
    # precision: [T(iou), R(recall), K(cat), A(area), M(maxDet)]
    prec = ev.eval["precision"]
    cat_ids = ev.params.catIds
    id_to_name = {c["id"]: c["name"] for c in gt.loadCats(cat_ids)}
    # GT box counts per category on the holdout images
    gt_counts = {cid: len(gt.getAnnIds(imgIds=ev.params.imgIds, catIds=[cid]))
                 for cid in cat_ids}

    rows = []
    for k, cid in enumerate(cat_ids):
        p = prec[:, :, k, 0, -1]
        ap = p[p > -1].mean() if (p > -1).any() else float("nan")
        p50 = prec[0, :, k, 0, -1]
        ap50 = p50[p50 > -1].mean() if (p50 > -1).any() else float("nan")
        rows.append((id_to_name.get(cid, str(cid)), ap50, ap, gt_counts[cid]))
    rows.sort(key=lambda r: (np.nan_to_num(r[1], nan=-1)), reverse=True)
    overall50 = np.nanmean([r[1] for r in rows])
    overall = np.nanmean([r[2] for r in rows])
    return rows, overall50, overall


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coco", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--holdout-frac", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--csv", default="")
    args = ap.parse_args()

    rows, o50, o = per_class_table(args.coco, args.images, args.weights,
                                   args.holdout_frac, args.seed)
    print("# Per-class AP (holdout)\n")
    print("| class | AP@0.5 | AP@0.5:0.95 | GT boxes |")
    print("|---|---|---|---|")
    for name, ap50, ap, n in rows:
        print(f"| {name} | {ap50:.3f} | {ap:.3f} | {n} |")
    print(f"| **overall** | **{o50:.3f}** | **{o:.3f}** | — |")

    if args.csv:
        import csv, os
        os.makedirs(os.path.dirname(args.csv) or ".", exist_ok=True)
        with open(args.csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["class", "AP_50", "AP_50_95", "gt_boxes"])
            for name, ap50, ap, n in rows:
                w.writerow([name, f"{ap50:.4f}", f"{ap:.4f}", n])
        print(f"\nwrote {args.csv}")


if __name__ == "__main__":
    main()
