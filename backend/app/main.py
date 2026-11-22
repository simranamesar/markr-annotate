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

from . import db
from .models import ClassIn, AnnotationIn, EventIn
from .export import build_coco, build_yolo

BASE = Path(__file__).resolve().parent
DATA = BASE.parent.parent / "data"
IMAGES_DIR = DATA / "images"
IMAGES_DIR.mkdir(parents=True, exist_ok=True)


@asynccontextmanager
async def lifespan(app: FastAPI):
    db.init_db()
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
def index():
    return (BASE / "static" / "index.html").read_text()


app.mount("/static", StaticFiles(directory=BASE / "static"), name="static")
