"""Raster outputs: indexed PNG masks and annotated preview JPEGs.

Kept separate from export.py (which is pure text/dict conversion) because these
need Pillow and, for previews, the source image on disk. All drawing is our own
code over Pillow primitives.
"""
import io
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def _hex_to_rgb(h: str | None, fallback=(42, 91, 215)) -> tuple[int, int, int]:
    if not h:
        return fallback
    h = h.lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    try:
        return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))
    except (ValueError, IndexError):
        return fallback


def class_index_map(classes: list[dict]) -> list[dict]:
    """Stable 1-based index per class (0 is reserved for background)."""
    ordered = sorted(classes, key=lambda c: c["id"])
    return [{**c, "index": i + 1} for i, c in enumerate(ordered)]


def build_mask_pngs(images, annotations, classes) -> dict[str, bytes]:
    """One indexed-PNG mask per image; pixel value = class index (0 = background).

    A palette is attached from each class's colour so the PNG is viewable, but the
    index values are what a training pipeline reads. Returns {filename: png_bytes}
    plus a classes.txt mapping index -> name.
    """
    indexed = class_index_map(classes)
    idx_of = {c["id"]: c["index"] for c in indexed}

    # palette: entry 0 = black (background), then one colour per class index
    palette = [0, 0, 0]
    for c in indexed:
        palette.extend(_hex_to_rgb(c.get("color")))
    palette.extend([0, 0, 0] * (256 - len(indexed) - 1))

    anns_by_img: dict[int, list] = {}
    for a in annotations:
        if a.get("status") == "rejected":
            continue
        anns_by_img.setdefault(a["image_id"], []).append(a)

    out: dict[str, bytes] = {}
    for im in images:
        W, H = int(im["width"]), int(im["height"])
        mask = Image.new("P", (W, H), 0)
        mask.putpalette(palette)
        draw = ImageDraw.Draw(mask)
        for a in anns_by_img.get(im["id"], []):
            ci = idx_of.get(a["class_id"])
            if ci is None:
                continue
            segs = a.get("segmentation")
            if segs:
                for poly in segs:
                    pts = list(zip(poly[0::2], poly[1::2]))
                    if len(pts) >= 3:
                        draw.polygon(pts, fill=ci)
            else:
                x, y, w, h = a["bbox"]
                draw.rectangle([x, y, x + w, y + h], fill=ci)
        buf = io.BytesIO()
        mask.save(buf, format="PNG")
        stem = im["filename"].rsplit(".", 1)[0]
        out[f"{stem}.png"] = buf.getvalue()

    legend = "\n".join(f"{c['index']}\t{c['name']}" for c in indexed)
    out["classes.txt"] = ("index\tname\n0\tbackground\n" + legend + "\n").encode()
    return out


def _font(size: int):
    for name in ("DejaVuSans.ttf", "Arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def build_preview_jpegs(images, annotations, classes, images_dir: Path) -> dict[str, bytes]:
    """Each image with its boxes, mask outlines and class labels drawn on top.

    For checking and for report/demo figures — not for training. Returns
    {filename: jpeg_bytes}; images whose file is missing are skipped.
    """
    color_of = {c["id"]: _hex_to_rgb(c.get("color")) for c in classes}
    name_of = {c["id"]: c["name"] for c in classes}
    anns_by_img: dict[int, list] = {}
    for a in annotations:
        if a.get("status") == "rejected":
            continue
        anns_by_img.setdefault(a["image_id"], []).append(a)

    out: dict[str, bytes] = {}
    for im in images:
        path = images_dir / im["filename"]
        if not path.exists():
            continue
        try:
            base = Image.open(path).convert("RGB")
        except OSError:
            continue
        draw = ImageDraw.Draw(base, "RGBA")
        font = _font(max(12, base.width // 60))
        for a in anns_by_img.get(im["id"], []):
            col = color_of.get(a["class_id"], (42, 91, 215))
            segs = a.get("segmentation")
            if segs:
                for poly in segs:
                    pts = list(zip(poly[0::2], poly[1::2]))
                    if len(pts) >= 3:
                        draw.polygon(pts, fill=col + (60,), outline=col + (255,))
            x, y, w, h = a["bbox"]
            draw.rectangle([x, y, x + w, y + h], outline=col + (255,), width=3)
            label = name_of.get(a["class_id"], "")
            if label:
                tb = draw.textbbox((0, 0), label, font=font)
                tw, th = tb[2] - tb[0], tb[3] - tb[1]
                ly = max(0, y - th - 6)
                draw.rectangle([x, ly, x + tw + 8, ly + th + 6], fill=col + (255,))
                draw.text((x + 4, ly + 2), label, fill=(255, 255, 255), font=font)
        buf = io.BytesIO()
        base.save(buf, format="JPEG", quality=85)
        stem = im["filename"].rsplit(".", 1)[0]
        out[f"{stem}.jpg"] = buf.getvalue()
    return out
