"""Shared detection training/eval helpers (our own code, on torchvision).

Used by train_detector.py (produce fine-tuned weights for the app) and
improve_loop.py (the mAP-vs-labeled-data experiment).
"""
from __future__ import annotations
import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image


class CocoDetDataset(torch.utils.data.Dataset):
    """Reads a COCO json (boxes) + image folder. category ids are remapped to
    contiguous 1..K; 0 is background. `class_names` is the K-list in id order."""

    def __init__(self, coco_json: str, images_dir: str, image_ids=None, train=False):
        data = json.loads(Path(coco_json).read_text())
        cats = sorted(data["categories"], key=lambda c: c["id"])
        self.class_names = [c["name"] for c in cats]
        self._cat_to_idx = {c["id"]: i + 1 for i, c in enumerate(cats)}
        self.images_dir = Path(images_dir)
        self._imgs = {im["id"]: im for im in data["images"]}
        self._anns = {}
        for a in data["annotations"]:
            self._anns.setdefault(a["image_id"], []).append(a)
        self.ids = image_ids if image_ids is not None else list(self._imgs.keys())
        self.train = train

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        import torchvision.transforms.functional as F
        img_id = self.ids[i]
        im = self._imgs[img_id]
        img = Image.open(self.images_dir / im["file_name"]).convert("RGB")
        boxes, labels = [], []
        for a in self._anns.get(img_id, []):
            x, y, w, h = a["bbox"]
            if w <= 1 or h <= 1:
                continue
            boxes.append([x, y, x + w, y + h])
            labels.append(self._cat_to_idx[a["category_id"]])
        t = F.to_tensor(img)
        if self.train and random.random() < 0.5:        # horizontal flip aug
            t = F.hflip(t)
            W = t.shape[2]
            boxes = [[W - b[2], b[1], W - b[0], b[3]] for b in boxes]
        target = {
            "boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
            "labels": torch.tensor(labels, dtype=torch.int64),
            "image_id": torch.tensor([img_id]),
        }
        return t, target


def collate(batch):
    return tuple(zip(*batch))


def build_model(num_classes: int, pretrained: bool = True):
    """Faster R-CNN with a fresh K+1 head on the COCO-pretrained backbone/RPN."""
    from torchvision.models.detection import (
        fasterrcnn_resnet50_fpn, FasterRCNN_ResNet50_FPN_Weights)
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
    weights = FasterRCNN_ResNet50_FPN_Weights.DEFAULT if pretrained else None
    # weights_backbone=None: when weights=DEFAULT the backbone is already included;
    # when weights=None this avoids a separate ImageNet-backbone download.
    model = fasterrcnn_resnet50_fpn(weights=weights, weights_backbone=None)
    in_feat = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_feat, num_classes + 1)
    return model


def train(model, dataset, device, epochs=10, bs=4, lr=0.005, log=print):
    loader = torch.utils.data.DataLoader(dataset, batch_size=bs, shuffle=True,
                                         collate_fn=collate, num_workers=2)
    model.to(device).train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=max(1, epochs // 3), gamma=0.1)
    for ep in range(epochs):
        tot = 0.0
        for imgs, targets in loader:
            imgs = [i.to(device) for i in imgs]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            loss_dict = model(imgs, targets)
            loss = sum(loss_dict.values())
            opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss)
        sched.step()
        log(f"  epoch {ep+1}/{epochs}  loss={tot/max(1,len(loader)):.3f}")
    return model


@torch.inference_mode()
def evaluate_map(model, dataset, device, coco_json: str):
    """COCO mAP on `dataset` against the full GT json, via pycocotools."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    model.to(device).eval()
    idx_to_cat = {v: k for k, v in dataset._cat_to_idx.items()}
    loader = torch.utils.data.DataLoader(dataset, batch_size=1, collate_fn=collate)
    dets = []
    for imgs, targets in loader:
        img = imgs[0].to(device)
        out = model([img])[0]
        img_id = int(targets[0]["image_id"])
        for b, l, s in zip(out["boxes"].cpu(), out["labels"].cpu(), out["scores"].cpu()):
            x1, y1, x2, y2 = [float(v) for v in b]
            dets.append({"image_id": img_id, "category_id": idx_to_cat.get(int(l), int(l)),
                         "bbox": [x1, y1, x2 - x1, y2 - y1], "score": float(s)})
    gt = COCO(coco_json)
    if not dets:
        return {"mAP_50_95": 0.0, "mAP_50": 0.0}
    dt = gt.loadRes(dets)
    ev = COCOeval(gt, dt, "bbox")
    ev.params.imgIds = [int(dataset._imgs[i]["id"]) for i in dataset.ids]
    ev.evaluate(); ev.accumulate(); ev.summarize()
    return {"mAP_50_95": float(ev.stats[0]), "mAP_50": float(ev.stats[1])}


def split_ids(coco_json, holdout_frac=0.2, seed=0):
    data = json.loads(Path(coco_json).read_text())
    ids = [im["id"] for im in data["images"]]
    random.Random(seed).shuffle(ids)
    k = int(len(ids) * (1 - holdout_frac))
    return ids[:k], ids[k:]      # train_ids, holdout_ids
