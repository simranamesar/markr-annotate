"""FastAPI application: serves the annotation UI and the JSON API.

This single service satisfies the "web application" requirement: axum-style,
a browser opens `/` and talks to `/api/*`. The GPU model service (detector +
SAM) is a separate service added in a later phase; the detector interface it
will implement is sketched in app/assist.py.
"""
import io
import json
import zipfile
from pathlib import Path

from contextlib import asynccontextmanager

from fastapi import FastAPI, UploadFile, File, HTTPException, Query
from fastapi.responses import HTMLResponse, FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel

from . import db
from . import assist_client
from .models import ClassIn, AnnotationIn, EventIn
from .export import build_coco, build_yolo

BASE = Path(__file__).resolve().parent
DATA = BASE.parent.parent / "data"
IMAGES_DIR = DATA / "images"
IMAGES_DIR.mkdir(parents=True, exist_ok=True)


PRESETS_PATH = BASE / "presets.json"


def _load_presets() -> list[dict]:
    try:
        return json.loads(PRESETS_PATH.read_text())
    except Exception:
        return []


def _ensure_preset_classes():
    """Make sure every class named by a preset exists in the DB."""
    names = {n for p in _load_presets() for n in p.get("classes", [])}
    if not names:
        return
    conn = db.get_conn()
    for n in sorted(names):
        conn.execute("INSERT OR IGNORE INTO classes (name, coco_id) VALUES (?, NULL)", (n,))
    conn.commit()
    conn.close()


@asynccontextmanager
async def lifespan(app: FastAPI):
    db.init_db()
    _ensure_preset_classes()
    yield


app = FastAPI(title="Markr — AI-Assisted Image Annotation", lifespan=lifespan)


# ---------------- Classes ----------------
@app.get("/api/classes")
def list_classes():
    conn = db.get_conn()
    rows = conn.execute("SELECT * FROM classes ORDER BY name").fetchall()
    conn.close()
    return db.rows_to_dicts(rows)


@app.post("/api/classes")
def add_class(payload: ClassIn):
    conn = db.get_conn()
    try:
        cur = conn.execute(
            "INSERT INTO classes (name, coco_id) VALUES (?, ?)",
            (payload.name, payload.coco_id),
        )
        conn.commit()
        cid = cur.lastrowid
    except Exception:
        conn.close()
        raise HTTPException(400, "class exists or invalid")
    row = conn.execute("SELECT * FROM classes WHERE id=?", (cid,)).fetchone()
    conn.close()
    return dict(row)


# ---------------- Images ----------------
@app.post("/api/images")
async def upload_image(file: UploadFile = File(...),
                       source: str = "upload", split: str = "pool"):
    raw = await file.read()
    try:
        img = Image.open(io.BytesIO(raw))
        img.verify()
        img = Image.open(io.BytesIO(raw))
        w, h = img.size
    except Exception:
        raise HTTPException(400, "not a valid image")

    conn = db.get_conn()
    cur = conn.execute(
        "INSERT INTO images (filename, width, height, source, split, created_at)"
        " VALUES (?,?,?,?,?,?)",
        (file.filename, w, h, source, split, db.now()),
    )
    conn.commit()
    image_id = cur.lastrowid
    conn.close()

    # Store with id prefix so names never collide.
    ext = (file.filename.rsplit(".", 1)[-1] if "." in file.filename else "png").lower()
    stored = IMAGES_DIR / f"{image_id}.{ext}"
    stored.write_bytes(raw)

    conn = db.get_conn()
    conn.execute("UPDATE images SET filename=? WHERE id=?",
                 (stored.name, image_id))
    conn.commit()
    conn.close()
    return {"id": image_id, "filename": stored.name, "width": w, "height": h}


@app.get("/api/images")
def list_images(split: str | None = None):
    conn = db.get_conn()
    if split:
        rows = conn.execute("SELECT * FROM images WHERE split=? ORDER BY id",
                            (split,)).fetchall()
    else:
        rows = conn.execute("SELECT * FROM images ORDER BY id").fetchall()
    # attach annotation counts so the UI can show progress
    out = []
    for r in rows:
        d = dict(r)
        d["n_annotations"] = conn.execute(
            "SELECT COUNT(*) FROM annotations WHERE image_id=? AND status!='rejected'",
            (r["id"],),
        ).fetchone()[0]
        out.append(d)
    conn.close()
    return out


@app.get("/api/images/{image_id}/file")
def get_image_file(image_id: int):
    conn = db.get_conn()
    row = conn.execute("SELECT filename FROM images WHERE id=?",
                       (image_id,)).fetchone()
    conn.close()
    if not row:
        raise HTTPException(404, "no such image")
    path = IMAGES_DIR / row["filename"]
    if not path.exists():
        raise HTTPException(404, "file missing")
    return FileResponse(path)


# ---------------- Annotations ----------------
@app.get("/api/images/{image_id}/annotations")
def list_annotations(image_id: int):
    conn = db.get_conn()
    rows = conn.execute(
        "SELECT * FROM annotations WHERE image_id=? ORDER BY id", (image_id,)
    ).fetchall()
    conn.close()
    return [db.parse_json_fields(dict(r), ["bbox", "segmentation"]) for r in rows]


@app.post("/api/images/{image_id}/annotations")
def create_annotation(image_id: int, payload: AnnotationIn):
    conn = db.get_conn()
    if not conn.execute("SELECT 1 FROM images WHERE id=?", (image_id,)).fetchone():
        conn.close()
        raise HTTPException(404, "no such image")
    t = db.now()
    cur = conn.execute(
        "INSERT INTO annotations (image_id, class_id, bbox, segmentation,"
        " source, confidence, status, round, created_at, updated_at)"
        " VALUES (?,?,?,?,?,?,?,?,?,?)",
        (
            image_id, payload.class_id,
            json.dumps(payload.bbox),
            json.dumps(payload.segmentation) if payload.segmentation else None,
            payload.source, payload.confidence, payload.status, payload.round, t, t,
        ),
    )
    conn.commit()
    aid = cur.lastrowid
    row = conn.execute("SELECT * FROM annotations WHERE id=?", (aid,)).fetchone()
    conn.close()
    return db.parse_json_fields(dict(row), ["bbox", "segmentation"])


@app.put("/api/annotations/{ann_id}")
def update_annotation(ann_id: int, payload: AnnotationIn):
    conn = db.get_conn()
    if not conn.execute("SELECT 1 FROM annotations WHERE id=?", (ann_id,)).fetchone():
        conn.close()
        raise HTTPException(404, "no such annotation")
    conn.execute(
        "UPDATE annotations SET class_id=?, bbox=?, segmentation=?, source=?,"
        " confidence=?, status=?, round=?, updated_at=? WHERE id=?",
        (
            payload.class_id,
            json.dumps(payload.bbox),
            json.dumps(payload.segmentation) if payload.segmentation else None,
            payload.source, payload.confidence, payload.status, payload.round,
            db.now(), ann_id,
        ),
    )
    conn.commit()
    row = conn.execute("SELECT * FROM annotations WHERE id=?", (ann_id,)).fetchone()
    conn.close()
    return db.parse_json_fields(dict(row), ["bbox", "segmentation"])


@app.delete("/api/annotations/{ann_id}")
def delete_annotation(ann_id: int):
    conn = db.get_conn()
    conn.execute("DELETE FROM annotations WHERE id=?", (ann_id,))
    conn.commit()
    conn.close()
    return {"deleted": ann_id}


# ---------------- AI assist (proxies to the model service) ----------------
def _image_row(image_id: int):
    conn = db.get_conn()
    row = conn.execute("SELECT * FROM images WHERE id=?", (image_id,)).fetchone()
    conn.close()
    if not row:
        raise HTTPException(404, "no such image")
    return row


def _image_bytes(row):
    path = IMAGES_DIR / row["filename"]
    if not path.exists():
        raise HTTPException(404, "image file missing")
    return path.read_bytes()


def _class_id_by_name(name: str):
    conn = db.get_conn()
    row = conn.execute("SELECT id FROM classes WHERE name=?", (name,)).fetchone()
    conn.close()
    return row["id"] if row else None


@app.get("/api/presets")
def list_presets():
    """Use-case templates for the 'new project' gallery."""
    return _load_presets()


@app.get("/api/model/health")
def model_health():
    try:
        return {"available": True, **assist_client.health()}
    except assist_client.ModelUnavailable as e:
        return {"available": False, "reason": str(e)}


@app.get("/api/models")
def model_list():
    """Detector models the model service can serve (for the model selector)."""
    try:
        return assist_client.models()
    except assist_client.ModelUnavailable as e:
        return {"detectors": [], "reason": str(e)}


@app.post("/api/images/{image_id}/detect")
def detect_proposals(image_id: int, conf: float = 0.5, model: str = "coco"):
    """Run the chosen detector and store its boxes as 'proposed' annotations.

    Proposals the user hasn't confirmed get status='proposed' and source='proposal',
    so provenance (manual vs AI vs edited) is tracked for the effort analysis.
    """
    row = _image_row(image_id)
    try:
        proposals = assist_client.detect(_image_bytes(row), row["filename"], conf, model)
    except assist_client.ModelUnavailable as e:
        raise HTTPException(503, f"model service unavailable: {e}")

    conn = db.get_conn()
    created, skipped = [], []
    t = db.now()
    for p in proposals:
        cid = _class_id_by_name(p["label"])
        if cid is None:
            skipped.append(p["label"])
            continue
        cur = conn.execute(
            "INSERT INTO annotations (image_id, class_id, bbox, segmentation,"
            " source, confidence, status, round, created_at, updated_at)"
            " VALUES (?,?,?,?,?,?,?,?,?,?)",
            (image_id, cid, json.dumps(p["bbox"]), None,
             "proposal", p["score"], "proposed", 0, t, t),
        )
        row2 = conn.execute("SELECT * FROM annotations WHERE id=?",
                            (cur.lastrowid,)).fetchone()
        created.append(db.parse_json_fields(dict(row2), ["bbox", "segmentation"]))
    conn.commit()
    conn.close()
    return {"created": created, "skipped_unknown_classes": sorted(set(skipped))}


@app.post("/api/queue")
def review_queue(model: str = "coco"):
    """Active learning in the product: score every image by the detector's
    uncertainty (1 - mean of its top-3 box scores) and return image ids ordered
    most-uncertain first, so the user labels the most informative images first."""
    conn = db.get_conn()
    imgs = db.rows_to_dicts(conn.execute("SELECT * FROM images ORDER BY id").fetchall())
    conn.close()
    scored = []
    for im in imgs:
        path = IMAGES_DIR / im["filename"]
        if not path.exists():
            continue
        try:
            props = assist_client.detect(path.read_bytes(), im["filename"], 0.0, model)
        except assist_client.ModelUnavailable as e:
            raise HTTPException(503, f"model service unavailable: {e}")
        top = sorted((p["score"] for p in props), reverse=True)[:3]
        uncertainty = 1.0 - (sum(top) / len(top) if top else 0.0)
        scored.append({"image_id": im["id"], "uncertainty": round(uncertainty, 4),
                       "n_proposals": len(props)})
    scored.sort(key=lambda s: s["uncertainty"], reverse=True)
    return {"queue": scored}


@app.post("/api/images/{image_id}/embed")
def embed_image(image_id: int):
    row = _image_row(image_id)
    try:
        return assist_client.embed(image_id, _image_bytes(row), row["filename"])
    except assist_client.ModelUnavailable as e:
        raise HTTPException(503, f"model service unavailable: {e}")


class SegmentBody(BaseModel):
    points: list[list[float]] | None = None
    labels: list[int] | None = None
    box: list[float] | None = None


@app.post("/api/images/{image_id}/segment")
def segment_image(image_id: int, body: SegmentBody):
    """Return polygon(s) from SAM for the given clicks/box. Not saved until the
    user confirms (the frontend then POSTs it as an annotation)."""
    _image_row(image_id)
    try:
        polys = assist_client.segment(image_id, body.points, body.labels, body.box)
    except assist_client.ModelUnavailable as e:
        raise HTTPException(503, f"model service unavailable: {e}")
    return {"polygons": polys}


# ---------------- Study mode ----------------
class StudyPlanIn(BaseModel):
    image_ids: list[int]
    class_id: int | None = None
    assignment: str = "alternate"   # alternate | first_half_manual
    participant: str = "p1"


@app.post("/api/study/plan")
def create_study_plan(p: StudyPlanIn):
    """Build a counterbalanced manual/assisted plan over a fixed image list."""
    conn = db.get_conn()
    conn.execute("DELETE FROM study_plan WHERE participant=?", (p.participant,))
    n = len(p.image_ids)
    for i, img in enumerate(p.image_ids):
        if p.assignment == "first_half_manual":
            mode = "manual" if i < n / 2 else "assisted"
        else:  # alternate, flipped for odd participants to counterbalance order
            flip = sum(ord(c) for c in p.participant) % 2
            mode = ("manual", "assisted")[(i + flip) % 2]
        conn.execute(
            "INSERT INTO study_plan (order_index, image_id, class_id, mode, participant)"
            " VALUES (?,?,?,?,?)", (i, img, p.class_id, mode, p.participant))
    conn.commit()
    conn.close()
    return get_study_plan(p.participant)


@app.get("/api/study/plan")
def get_study_plan(participant: str = "p1"):
    conn = db.get_conn()
    rows = conn.execute(
        "SELECT * FROM study_plan WHERE participant=? ORDER BY order_index",
        (participant,)).fetchall()
    classes = {c["id"]: c["name"] for c in conn.execute("SELECT * FROM classes")}
    conn.close()
    items = []
    for r in rows:
        d = dict(r)
        d["class_name"] = classes.get(r["class_id"])
        items.append(d)
    done = sum(1 for i in items if i["done"])
    return {"participant": participant, "total": len(items), "done": done, "items": items}


@app.post("/api/study/item/{order_index}/done")
def mark_study_item(order_index: int, participant: str = "p1"):
    conn = db.get_conn()
    conn.execute("UPDATE study_plan SET done=1 WHERE order_index=? AND participant=?",
                 (order_index, participant))
    conn.commit()
    conn.close()
    return {"ok": True}


@app.delete("/api/study/plan")
def clear_study_plan(participant: str = "p1"):
    conn = db.get_conn()
    conn.execute("DELETE FROM study_plan WHERE participant=?", (participant,))
    conn.commit()
    conn.close()
    return {"ok": True}


# ---------------- Effort events ----------------
@app.post("/api/events")
def log_event(payload: EventIn):
    conn = db.get_conn()
    conn.execute(
        "INSERT INTO events (image_id, annotation_id, type, mode, t_start, t_end,"
        " clicks, vertices, meta, created_at) VALUES (?,?,?,?,?,?,?,?,?,?)",
        (
            payload.image_id, payload.annotation_id, payload.type, payload.mode,
            payload.t_start, payload.t_end, payload.clicks, payload.vertices,
            json.dumps(payload.meta) if payload.meta else None, db.now(),
        ),
    )
    conn.commit()
    conn.close()
    return {"ok": True}


@app.get("/api/stats")
def stats():
    """Effort summary: seconds and clicks per image, split by mode."""
    conn = db.get_conn()
    rows = conn.execute(
        "SELECT mode, COUNT(*) n, AVG(t_end - t_start) avg_seconds,"
        " AVG(clicks) avg_clicks FROM events"
        " WHERE type='image_done' AND t_start IS NOT NULL AND t_end IS NOT NULL"
        " GROUP BY mode"
    ).fetchall()
    conn.close()
    return db.rows_to_dicts(rows)


# ---------------- Export ----------------
def _gather():
    conn = db.get_conn()
    images = db.rows_to_dicts(conn.execute("SELECT * FROM images").fetchall())
    classes = db.rows_to_dicts(conn.execute("SELECT * FROM classes").fetchall())
    anns = [
        db.parse_json_fields(dict(r), ["bbox", "segmentation"])
        for r in conn.execute("SELECT * FROM annotations").fetchall()
    ]
    conn.close()
    return images, anns, classes


@app.get("/api/export/coco")
def export_coco():
    images, anns, classes = _gather()
    return JSONResponse(build_coco(images, anns, classes))


@app.get("/api/export/yolo")
def export_yolo(segmentation: bool = Query(False)):
    images, anns, classes = _gather()
    files = build_yolo(images, anns, classes, segmentation=segmentation)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name, content in files.items():
            z.writestr(f"labels/{name}" if name != "classes.txt" else name, content)
    buf.seek(0)
    return Response(
        buf.read(), media_type="application/zip",
        headers={"Content-Disposition": "attachment; filename=yolo_export.zip"},
    )


# ---------------- Frontend ----------------
@app.get("/", response_class=HTMLResponse)
def landing():
    return (BASE / "static" / "index.html").read_text()


@app.get("/app", response_class=HTMLResponse)
def annotator():
    return (BASE / "static" / "app.html").read_text()


@app.get("/metrics", response_class=HTMLResponse)
def metrics_page():
    return (BASE / "static" / "metrics.html").read_text()


app.mount("/static", StaticFiles(directory=BASE / "static"), name="static")
