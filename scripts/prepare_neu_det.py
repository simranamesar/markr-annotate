#!/usr/bin/env python3
"""Convert the NEU-DET steel-defect dataset to Markr's COCO format.

NEU-DET ships Pascal-VOC XML boxes (6 classes). Mirrors vary a lot in layout
(images split across train/validation or per-class subfolders), so this script
indexes EVERY image and EVERY xml recursively under --src and matches them by
filename, instead of assuming one images/ + one annotations/ folder.

We do NOT bundle NEU-DET (licensing). Download a Kaggle/Roboflow mirror and
point --src at the extracted folder.

Usage:
    python scripts/prepare_neu_det.py --src data/neu_raw --out data/neu_det_coco
"""
import argparse
import json
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

NEU_CLASSES = ["crazing", "inclusion", "patches",
               "pitted_surface", "rolled-in_scale", "scratches"]
ALIASES = {
    "pitted_surface": "pitted_surface", "pitted-surface": "pitted_surface",
    "rolled-in_scale": "rolled-in_scale", "rolled-in-scale": "rolled-in_scale",
    "rolled_in_scale": "rolled-in_scale",
    "crazing": "crazing", "inclusion": "inclusion", "patches": "patches",
    "scratches": "scratches",
}
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="extracted NEU-DET folder")
    ap.add_argument("--out", default="data/neu_det_coco")
    args = ap.parse_args()

    src = Path(args.src)
    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)

    # index every image under src by filename stem (first occurrence wins)
    images_by_stem = {}
    for p in src.rglob("*"):
        if p.is_file() and p.suffix.lower() in IMG_EXTS:
            images_by_stem.setdefault(p.stem, p)
    xmls = sorted(src.rglob("*.xml"))
    print(f"indexed {len(images_by_stem)} images, {len(xmls)} annotation files under {src}")

    categories = [{"id": i + 1, "name": n, "supercategory": "defect"}
                  for i, n in enumerate(NEU_CLASSES)]
    cat_id = {n: i + 1 for i, n in enumerate(NEU_CLASSES)}

    images, annotations = [], []
    ann_id, img_id, missing = 1, 0, 0
    for xml in xmls:
        try:
            root = ET.parse(xml).getroot()
        except ET.ParseError:
            continue
        fname = root.findtext("filename") or xml.name
        stem = Path(fname).stem
        src_img = images_by_stem.get(stem) or images_by_stem.get(xml.stem)
        if not src_img:
            missing += 1
            continue

        # size: prefer the xml, else read the image
        size = root.find("size")
        W = int(float(size.findtext("width"))) if size is not None and size.findtext("width") else 0
        H = int(float(size.findtext("height"))) if size is not None and size.findtext("height") else 0
        if not W or not H:
            from PIL import Image
            with Image.open(src_img) as im:
                W, H = im.size

        img_id += 1
        out_name = f"{img_id:05d}{src_img.suffix.lower()}"
        shutil.copy(src_img, out / "images" / out_name)
        images.append({"id": img_id, "file_name": out_name, "width": W, "height": H})

        for obj in root.findall("object"):
            raw = (obj.findtext("name") or "").strip().lower()
            name = ALIASES.get(raw, raw)
            if name not in cat_id:
                continue
            b = obj.find("bndbox")
            if b is None:
                continue
            x1 = float(b.findtext("xmin")); y1 = float(b.findtext("ymin"))
            x2 = float(b.findtext("xmax")); y2 = float(b.findtext("ymax"))
            w, h = x2 - x1, y2 - y1
            if w <= 1 or h <= 1:
                continue
            annotations.append({
                "id": ann_id, "image_id": img_id, "category_id": cat_id[name],
                "bbox": [x1, y1, w, h], "area": w * h,
                "segmentation": [], "iscrowd": 0,
            })
            ann_id += 1

    coco = {"info": {"description": "NEU-DET (converted for Markr)"},
            "images": images, "annotations": annotations, "categories": categories}
    (out / "annotations.json").write_text(json.dumps(coco))
    if missing:
        print(f"note: {missing} annotation files had no matching image (skipped)")
    print(f"Wrote {len(images)} images, {len(annotations)} boxes, "
          f"{len(categories)} classes -> {out}")
    # per-class box counts (sanity)
    from collections import Counter
    cnt = Counter(a["category_id"] for a in annotations)
    for c in categories:
        print(f"  {c['name']:<18} {cnt.get(c['id'], 0)} boxes")
    print("\nNext: python scripts/train_detector.py --coco "
          f"{out}/annotations.json --images {out}/images --epochs 12 --out weights/neu_det.pth")


if __name__ == "__main__":
    main()
