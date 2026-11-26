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


def build_model(num_classes: int, pretrained: bool = True, arch: str = "faster_rcnn"):
    """Detection model with a fresh (K+1)-class head on a COCO-pretrained backbone.

    arch: 'faster_rcnn' (default) or 'retinanet' — used by the model-comparison study.
    """
    if arch == "retinanet":
        from torchvision.models.detection import (
            retinanet_resnet50_fpn_v2, RetinaNet_ResNet50_FPN_V2_Weights)
        from torchvision.models.detection.retinanet import RetinaNetClassificationHead
        import functools, torch.nn as nn
        weights = RetinaNet_ResNet50_FPN_V2_Weights.DEFAULT if pretrained else None
        model = retinanet_resnet50_fpn_v2(weights=weights, weights_backbone=None)
        in_ch = model.backbone.out_channels
        n_anchors = model.anchor_generator.num_anchors_per_location()[0]
        model.head.classification_head = RetinaNetClassificationHead(
            in_ch, n_anchors, num_classes + 1,
            norm_layer=functools.partial(nn.GroupNorm, 32))
        return model
    # default: Faster R-CNN
    from torchvision.models.detection import (
        fasterrcnn_resnet50_fpn, FasterRCNN_ResNet50_FPN_Weights)
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
    weights = FasterRCNN_ResNet50_FPN_Weights.DEFAULT if pretrained else None
    model = fasterrcnn_resnet50_fpn(weights=weights, weights_backbone=None)
    in_feat = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_feat, num_classes + 1)
    return model


@torch.inference_mode()
def image_uncertainty(model, dataset, device):
    """Per-image uncertainty for active learning: 1 - (mean of top-k box scores).

    No detections → max uncertainty (1.0). Returns {image_id: uncertainty}.
    """
    model.to(device).eval()
    loader = torch.utils.data.DataLoader(dataset, batch_size=1, collate_fn=collate)
    out = {}
    for imgs, targets in loader:
        img = imgs[0].to(device)
        pred = model([img])[0]
        scores = pred["scores"].cpu().numpy()
        img_id = int(targets[0]["image_id"])
        top = sorted(scores, reverse=True)[:5]
        out[img_id] = 1.0 - (float(np.mean(top)) if len(top) else 0.0)
    return out


def train_one_epoch(model, loader, opt, device):
    model.to(device).train()
    tot = 0.0
    for imgs, targets in loader:
        imgs = [i.to(device) for i in imgs]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
        loss = sum(model(imgs, targets).values())
        opt.zero_grad(); loss.backward(); opt.step()
        tot += float(loss.detach())
    return tot / max(1, len(loader))


def make_optimizer_scheduler(model, lr=0.005, epochs=10):
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=max(1, epochs // 3), gamma=0.1)
    return opt, sched


def train(model, dataset, device, epochs=10, bs=4, lr=0.005, log=print):
    loader = torch.utils.data.DataLoader(dataset, batch_size=bs, shuffle=True,
                                         collate_fn=collate, num_workers=2)
    opt, sched = make_optimizer_scheduler(model, lr, epochs)
    for ep in range(epochs):
        avg = train_one_epoch(model, loader, opt, device)
        sched.step()
        log(f"  epoch {ep+1}/{epochs}  loss={avg:.3f}")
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
