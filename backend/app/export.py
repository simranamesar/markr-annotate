"""Export annotations to standard formats.

COCO JSON (boxes + polygon segmentation) is the primary format; YOLO txt
(detection and segmentation) is produced for fine-tuning. All conversion is
our own code; pycocotools is only used by the evaluation scripts, not here.
"""
import csv
import io
import json
from typing import Any
from xml.sax.saxutils import escape


def _seg_to_bbox_area(segmentation, bbox):
    """COCO needs an area; use polygon area when available, else bbox area."""
    x, y, w, h = bbox
    if not segmentation:
        return float(w * h)
    total = 0.0
    for poly in segmentation:
        # shoelace formula
        pts = list(zip(poly[0::2], poly[1::2]))
        s = 0.0
        for i in range(len(pts)):
            x1, y1 = pts[i]
            x2, y2 = pts[(i + 1) % len(pts)]
            s += x1 * y2 - x2 * y1
        total += abs(s) / 2.0
    return float(total) if total > 0 else float(w * h)


def build_coco(images: list[dict], annotations: list[dict],
               classes: list[dict]) -> dict[str, Any]:
    """Assemble a COCO-format dict from DB rows (already JSON-parsed)."""
    cats, cat_id_map = [], {}
    for c in classes:
        cid = c["coco_id"] if c.get("coco_id") else c["id"]
        cat_id_map[c["id"]] = cid
        cats.append({"id": cid, "name": c["name"], "supercategory": ""})

    coco_images = [
        {
            "id": im["id"],
            "file_name": im["filename"],
            "width": im["width"],
            "height": im["height"],
        }
        for im in images
    ]

    coco_anns = []
    for a in annotations:
        if a.get("status") == "rejected":
            continue
        bbox = a["bbox"]
        seg = a.get("segmentation") or []
        coco_anns.append(
            {
                "id": a["id"],
                "image_id": a["image_id"],
                "category_id": cat_id_map.get(a["class_id"], a["class_id"]),
                "bbox": [round(v, 2) for v in bbox],
                "area": round(_seg_to_bbox_area(seg, bbox), 2),
                "segmentation": seg,
                "iscrowd": 0,
            }
        )

    return {
        "info": {"description": "AI-Assisted Annotation export", "version": "1.0"},
        "licenses": [],
        "images": coco_images,
        "annotations": coco_anns,
        "categories": cats,
    }


def build_yolo(images: list[dict], annotations: list[dict],
               classes: list[dict], segmentation: bool = False) -> dict[str, str]:
    """Return {txt_filename: contents} in YOLO format.

    Detection: `cls cx cy w h` (normalised).
    Segmentation: `cls x1 y1 x2 y2 ...` (normalised polygon).
    Class index is the 0-based position in the sorted class list (YOLO style),
    with a classes.txt mapping so the indices are documented.
    """
    class_order = sorted(classes, key=lambda c: c["id"])
    idx_of = {c["id"]: i for i, c in enumerate(class_order)}
    im_by_id = {im["id"]: im for im in images}

    out: dict[str, str] = {}
    out["classes.txt"] = "\n".join(c["name"] for c in class_order) + "\n"

    per_image: dict[int, list[str]] = {im["id"]: [] for im in images}
    for a in annotations:
        if a.get("status") == "rejected":
            continue
        im = im_by_id.get(a["image_id"])
        if not im:
            continue
        W, H = im["width"], im["height"]
        ci = idx_of.get(a["class_id"])
        if ci is None:
            continue
        if segmentation and a.get("segmentation"):
            parts = [str(ci)]
            for poly in a["segmentation"]:
                for j in range(0, len(poly), 2):
                    parts.append(f"{poly[j]/W:.6f}")
                    parts.append(f"{poly[j+1]/H:.6f}")
            per_image[a["image_id"]].append(" ".join(parts))
        else:
            x, y, w, h = a["bbox"]
            cx, cy = (x + w / 2) / W, (y + h / 2) / H
            per_image[a["image_id"]].append(
                f"{ci} {cx:.6f} {cy:.6f} {w/W:.6f} {h/H:.6f}"
            )

    for im in images:
        stem = im["filename"].rsplit(".", 1)[0]
        out[f"{stem}.txt"] = "\n".join(per_image[im["id"]]) + (
            "\n" if per_image[im["id"]] else ""
        )
    return out


def build_csv(images: list[dict], annotations: list[dict],
              classes: list[dict]) -> str:
    """Return a flat CSV: one row per non-rejected annotation.

    A simple, spreadsheet-friendly view of the dataset — image, class, box and
    provenance — alongside the COCO/YOLO/VOC exports. All boxes are in pixels.
    """
    name_of = {c["id"]: c["name"] for c in classes}
    im_by_id = {im["id"]: im for im in images}
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["image", "width", "height", "class",
                "x", "y", "w", "h", "has_mask", "source", "status"])
    for a in annotations:
        if a.get("status") == "rejected":
            continue
        im = im_by_id.get(a["image_id"])
        if not im:
            continue
        bbox = a.get("bbox") or [0, 0, 0, 0]
        x, y, bw, bh = (round(float(v), 2) for v in bbox)
        w.writerow([
            im["filename"], im["width"], im["height"],
            name_of.get(a["class_id"], a["class_id"]),
            x, y, bw, bh,
            1 if a.get("segmentation") else 0,
            a.get("source", ""), a.get("status", ""),
        ])
    return buf.getvalue()


def build_voc(images: list[dict], annotations: list[dict],
              classes: list[dict]) -> dict[str, str]:
    """Return {xml_filename: contents} in Pascal VOC format (one XML per image).

    VOC is a detection format, so only bounding boxes are written (segmentation
    is kept in the COCO/YOLO exports). All XML is built in our own code.
    """
    name_of = {c["id"]: c["name"] for c in classes}
    im_by_id = {im["id"]: im for im in images}
    per_image: dict[int, list[str]] = {im["id"]: [] for im in images}

    for a in annotations:
        if a.get("status") == "rejected":
            continue
        im = im_by_id.get(a["image_id"])
        if not im:
            continue
        name = name_of.get(a["class_id"])
        if name is None:
            continue
        x, y, w, h = a["bbox"]
        xmin, ymin = int(round(x)), int(round(y))
        xmax, ymax = int(round(x + w)), int(round(y + h))
        per_image[a["image_id"]].append(
            "  <object>\n"
            f"    <name>{escape(str(name))}</name>\n"
            "    <pose>Unspecified</pose>\n    <truncated>0</truncated>\n"
            "    <difficult>0</difficult>\n"
            f"    <bndbox>\n      <xmin>{xmin}</xmin>\n      <ymin>{ymin}</ymin>\n"
            f"      <xmax>{xmax}</xmax>\n      <ymax>{ymax}</ymax>\n    </bndbox>\n"
            "  </object>"
        )

    out: dict[str, str] = {}
    for im in images:
        stem = im["filename"].rsplit(".", 1)[0]
        objs = "\n".join(per_image[im["id"]])
        out[f"{stem}.xml"] = (
            "<annotation>\n"
            "  <folder>images</folder>\n"
            f"  <filename>{escape(str(im['filename']))}</filename>\n"
            "  <source><database>Markr</database></source>\n"
            f"  <size>\n    <width>{im['width']}</width>\n"
            f"    <height>{im['height']}</height>\n    <depth>3</depth>\n  </size>\n"
            "  <segmented>0</segmented>\n"
            + (objs + "\n" if objs else "")
            + "</annotation>\n"
        )
    return out
