#!/usr/bin/env python3
"""Fine-tune the detector on a COCO-format dataset (e.g. NEU-DET) and save a
checkpoint the model service can serve.

The saved checkpoint is {"model": state_dict, "class_names": [...]}. Point the
model service at it with MARKR_DETECTOR_WEIGHTS=<path> to serve the domain model.

Usage (on the GPU box):
    python scripts/train_detector.py \
        --coco data/neu_det_coco/annotations.json \
        --images data/neu_det_coco/images \
        --epochs 12 --out weights/neu_det_fasterrcnn.pth
"""
import argparse
import json
from pathlib import Path

import torch
import det_common as dc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coco", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=0.005)
    ap.add_argument("--holdout-frac", type=float, default=0.2)
    ap.add_argument("--eval-every", type=int, default=3, help="eval holdout every N epochs (0=only at end)")
    ap.add_argument("--out", default="weights/detector_finetuned.pth")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")

    train_ids, holdout_ids = dc.split_ids(args.coco, args.holdout_frac, args.seed)
    train_ds = dc.CocoDetDataset(args.coco, args.images, train_ids, train=True)
    hold_ds = dc.CocoDetDataset(args.coco, args.images, holdout_ids, train=False)
    print(f"train={len(train_ds)}  holdout={len(hold_ds)}  classes={train_ds.class_names}")

    model = dc.build_model(len(train_ds.class_names), pretrained=True)

    # round 0: pretrained-head baseline on the holdout (before fine-tuning)
    r0 = dc.evaluate_map(model, hold_ds, device, args.coco)
    print(f"round 0 (untrained head) holdout mAP@0.5={r0['mAP_50']:.3f}")

    # train epoch-by-epoch, evaluate the holdout, keep the best checkpoint
    import copy
    loader = torch.utils.data.DataLoader(train_ds, batch_size=args.batch_size,
                                         shuffle=True, collate_fn=dc.collate, num_workers=2)
    opt, sched = dc.make_optimizer_scheduler(model, args.lr, args.epochs)
    history, best = [], {"mAP_50": -1.0}
    best_state = None
    for ep in range(args.epochs):
        avg = dc.train_one_epoch(model, loader, opt, device)
        sched.step()
        ev = args.eval_every and ((ep + 1) % args.eval_every == 0 or ep + 1 == args.epochs)
        m = dc.evaluate_map(model, hold_ds, device, args.coco) if ev else None
        line = f"  epoch {ep+1}/{args.epochs} loss={avg:.3f}"
        if m:
            line += f"  mAP@0.5={m['mAP_50']:.3f}"
            history.append({"epoch": ep + 1, "loss": round(avg, 4), **m})
            if m["mAP_50"] > best["mAP_50"]:
                best = {"epoch": ep + 1, **m}
                best_state = copy.deepcopy(model.state_dict())
        print(line)

    if best_state is not None:
        model.load_state_dict(best_state)
    r1 = dc.evaluate_map(model, hold_ds, device, args.coco)
    print(f"round 1 (best, epoch {best.get('epoch','?')}) holdout "
          f"mAP@0.5={r1['mAP_50']:.3f} mAP@0.5:0.95={r1['mAP_50_95']:.3f}")

    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(),
                "class_names": train_ds.class_names}, out)
    metrics = {"round0_holdout": r0, "round1_holdout": r1, "best": best,
               "history": history, "classes": train_ds.class_names,
               "n_train": len(train_ds), "n_holdout": len(hold_ds),
               "epochs": args.epochs}
    Path(str(out) + ".metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"saved {out}")
    print(f"serve it:  MARKR_DETECTOR_WEIGHTS={out} uvicorn app.main:app ... (model service)")


if __name__ == "__main__":
    main()
