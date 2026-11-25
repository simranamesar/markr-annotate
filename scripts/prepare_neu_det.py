#!/usr/bin/env python3
"""Convert the NEU-DET steel-defect dataset to Markr's COCO format.

NEU-DET ships Pascal-VOC XML boxes (6 classes). This script reads a local copy
and writes one COCO JSON plus a flat images/ folder, ready to load into Markr
with scripts/load_dataset.py.

We do NOT bundle NEU-DET (licensing). Download it yourself, e.g. a Kaggle/Roboflow
mirror, and point --src at the extracted folder. Expected layout (either works):

    <src>/IMAGES/*.jpg  + <src>/ANNOTATIONS/*.xml          (classic NEU-DET)
    <src>/images/*.jpg  + <src>/annotations/*.xml

Usage:
    python scripts/prepare_neu_det.py --src /path/to/NEU-DET --out data/neu_det_coco
"""
import argparse
import json
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

NEU_CLASSES = ["crazing", "inclusion", "patches",
               "pitted_surface", "rolled-in_scale", "scratches"]
# Map NEU-DET's VOC names (which vary across mirrors) to canonical names.
ALIASES = {
    "pitted_surface": "pitted_surface", "pitted-surface": "pitted_surface",
    "rolled-in_scale": "rolled-in_scale", "rolled-in-scale": "rolled-in_scale",
    "crazing": "crazing", "inclusion": "inclusion", "patches": "patches",
    "scratches": "scratches",
}


def find_dirs(src: Path):
    for img_name in ("IMAGES", "images", "JPEGImages"):
        img = src / img_name
        if img.is_dir():
            break
    for ann_name in ("ANNOTATIONS", "annotations", "Annotations"):
        ann = src / ann_name
        if ann.is_dir():
            break
    if not img.is_dir() or not ann.is_dir():
        # search recursively as a fallback
        xmls = list(src.rglob("*.xml"))
        if not xmls:
            raise SystemExit(f"No annotations found under {src}")
        ann = xmls[0].parent
        img = ann.parent / "IMAGES"
        if not img.is_dir():
            cands = list(src.rglob("*.jpg")) + list(src.rglob("*.png"))
            img = cands[0].parent if cands else ann
    return img, ann


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="extracted NEU-DET folder")
    ap.add_argument("--out", default="data/neu_det_coco")
    args = ap.parse_args()

    src = Path(args.src)
    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    img_dir, ann_dir = find_dirs(src)

    categories = [{"id": i + 1, "name": n, "supercategory": "defect"}
                  for i, n in enumerate(NEU_CLASSES)]
    cat_id = {n: i + 1 for i, n in enumerate(NEU_CLASSES)}

    images, annotations = [], []
    ann_id = 1
    for img_id, xml in enumerate(sorted(ann_dir.glob("*.xml")), start=1):
        tree = ET.parse(xml)
        root = tree.getroot()
        fname = root.findtext("filename") or (xml.stem + ".jpg")
        size = root.find("size")
        W = int(size.findtext("width")); H = int(size.findtext("height"))

        src_img = img_dir / fname
        if not src_img.exists():
            for ext in (".jpg", ".png", ".bmp"):
                alt = img_dir / (xml.stem + ext)
                if alt.exists():
                    src_img = alt; fname = alt.name; break
        if not src_img.exists():
            print(f"  ! image missing for {xml.name}, skipping")
            continue
        shutil.copy(src_img, out / "images" / fname)
        images.append({"id": img_id, "file_name": fname, "width": W, "height": H})

        for obj in root.findall("object"):
            raw = (obj.findtext("name") or "").strip()
            name = ALIASES.get(raw, raw)
            if name not in cat_id:
                continue
            b = obj.find("bndbox")
            x1 = float(b.findtext("xmin")); y1 = float(b.findtext("ymin"))
            x2 = float(b.findtext("xmax")); y2 = float(b.findtext("ymax"))
            w, h = x2 - x1, y2 - y1
            annotations.append({
                "id": ann_id, "image_id": img_id, "category_id": cat_id[name],
                "bbox": [x1, y1, w, h], "area": w * h,
                "segmentation": [], "iscrowd": 0,
            })
            ann_id += 1

    coco = {"info": {"description": "NEU-DET (converted for Markr)"},
            "images": images, "annotations": annotations, "categories": categories}
    (out / "annotations.json").write_text(json.dumps(coco))
    print(f"Wrote {len(images)} images, {len(annotations)} boxes, "
          f"{len(categories)} classes -> {out}")
    print("Next: python scripts/load_dataset.py --coco "
          f"{out}/annotations.json --images {out}/images --source neu_det")


if __name__ == "__main__":
    main()
