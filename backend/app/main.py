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
from .models import ClassIn, ClassPatch, AnnotationIn, EventIn, ProjectIn, ProjectPatch
from .export import build_coco, build_yolo, build_voc, build_csv
from .render import build_mask_pngs, build_preview_jpegs

BASE = Path(__file__).resolve().parent
DATA = BASE.parent.parent / "data"
IMAGES_DIR = DATA / "images"
IMAGES_DIR.mkdir(parents=True, exist_ok=True)


PRESETS_PATH = BASE / "presets.json"


def _load_templates() -> list[dict]:
    """Optional starter label sets, shown when creating a project. They are
    pure conveniences: a new project can ignore them and define labels from
    scratch, and any copied label can be edited or deleted. No template is ever
    injected into the database on its own."""
    try:
        return json.loads(PRESETS_PATH.read_text())
    except Exception:
        return []


@asynccontextmanager
async def lifespan(app: FastAPI):
    db.init_db()
    yield


app = FastAPI(title="Markr — AI-Assisted Image Annotation", lifespan=lifespan)


def _resolve_project(project_id: int | None) -> int:
    # Fall back to the default project when the id is missing or stale (e.g. a
    # bookmarked ?project= that was since deleted), so uploads never hit a
    # foreign-key error against a project that no longer exists.
    if project_id is not None:
        conn = db.get_conn()
        exists = conn.execute("SELECT 1 FROM projects WHERE id=?", (project_id,)).fetchone()
        conn.close()
        if exists:
            return project_id
    return db.default_project_id()


# ---------------- Projects ----------------
@app.get("/api/projects")
def list_projects():
    conn = db.get_conn()
    rows = conn.execute("SELECT * FROM projects ORDER BY id").fetchall()
    out = []
    for r in rows:
        d = dict(r)
        d["n_classes"] = conn.execute(
            "SELECT COUNT(*) FROM classes WHERE project_id=?", (r["id"],)).fetchone()[0]
        d["n_images"] = conn.execute(
            "SELECT COUNT(*) FROM images WHERE project_id=?", (r["id"],)).fetchone()[0]
        d["n_annotations"] = conn.execute(
            "SELECT COUNT(*) FROM annotations a JOIN images i ON a.image_id=i.id"
            " WHERE i.project_id=? AND a.status!='rejected'", (r["id"],)).fetchone()[0]
        d["n_labeled_images"] = conn.execute(
            "SELECT COUNT(DISTINCT a.image_id) FROM annotations a JOIN images i ON a.image_id=i.id"
            " WHERE i.project_id=? AND a.status='confirmed'", (r["id"],)).fetchone()[0]
        out.append(d)
    conn.close()
    return out


@app.patch("/api/projects/{project_id}")
def update_project(project_id: int, patch: ProjectPatch):
    sets, vals = [], []
    if patch.name is not None: sets.append("name=?"); vals.append(patch.name)
    if patch.task is not None: sets.append("task=?"); vals.append(patch.task)
    if not sets:
        raise HTTPException(400, "nothing to update")
    vals.append(project_id)
    conn = db.get_conn()
    conn.execute(f"UPDATE projects SET {', '.join(sets)} WHERE id=?", vals)
    conn.commit()
    row = conn.execute("SELECT * FROM projects WHERE id=?", (project_id,)).fetchone()
    conn.close()
    if not row:
        raise HTTPException(404, "no such project")
    return dict(row)


@app.post("/api/projects")
def create_project(p: ProjectIn):
    # Gather optional starter labels: an explicit list wins, else a template.
    starter: list[str] = list(p.labels or [])
    if not starter and p.template_id:
        tpl = next((t for t in _load_templates() if t.get("id") == p.template_id), None)
        if tpl:
            starter = list(tpl.get("classes", []))
    conn = db.get_conn()
    cur = conn.execute(
        "INSERT INTO projects (name, task, created_at) VALUES (?,?,?)",
        (p.name, p.task, db.now()))
    pid = cur.lastrowid
    for i, name in enumerate(starter):
        conn.execute("INSERT OR IGNORE INTO classes (project_id, name, coco_id, color)"
                     " VALUES (?,?,NULL,?)", (pid, name, db.pick_color(i)))
    conn.commit()
    row = conn.execute("SELECT * FROM projects WHERE id=?", (pid,)).fetchone()
    conn.close()
    return dict(row)


@app.get("/api/projects/{project_id}/scorecard")
def project_scorecard(project_id: int):
    """How much the AI actually contributed, computed from provenance + events.

    No new models: every annotation already carries its source (manual /
    proposal / edited) and every accept/reject is logged, so we can report the
    AI's share of the final dataset and the proposal accept rate."""
    pid = _resolve_project(project_id)
    conn = db.get_conn()
    n_images = conn.execute("SELECT COUNT(*) FROM images WHERE project_id=?", (pid,)).fetchone()[0]
    by_source = {r["source"]: r["n"] for r in conn.execute(
        "SELECT a.source AS source, COUNT(*) AS n FROM annotations a"
        " JOIN images i ON a.image_id=i.id"
        " WHERE i.project_id=? AND a.status!='rejected' GROUP BY a.source", (pid,))}
    ev = {r["type"]: r["n"] for r in conn.execute(
        "SELECT e.type AS type, COUNT(*) AS n FROM events e"
        " JOIN images i ON e.image_id=i.id WHERE i.project_id=? GROUP BY e.type", (pid,))}
    conn.close()

    total = sum(by_source.values())
    ai = by_source.get("proposal", 0) + by_source.get("edited", 0)
    accepts, rejects = ev.get("accept", 0), ev.get("reject", 0)
    reviewed = accepts + rejects
    return {
        "images": n_images,
        "annotations": total,
        "by_source": by_source,
        "ai_share": round(ai / total, 3) if total else 0.0,
        "manual_share": round(by_source.get("manual", 0) / total, 3) if total else 0.0,
        "proposals_reviewed": reviewed,
        "accepts": accepts, "rejects": rejects,
        "accept_rate": round(accepts / reviewed, 3) if reviewed else None,
        "ai_masks": ev.get("ai_mask", 0) + ev.get("mask_boxes", 0),
        "preannotate_runs": ev.get("preannotate", 0),
    }


@app.delete("/api/projects/{project_id}")
def delete_project(project_id: int):
    conn = db.get_conn()
    # remove image files belonging to the project before cascading the rows
    for r in conn.execute("SELECT filename FROM images WHERE project_id=?", (project_id,)):
        f = IMAGES_DIR / r["filename"]
        if f.exists():
            f.unlink()
    conn.execute("DELETE FROM projects WHERE id=?", (project_id,))
    conn.commit()
    conn.close()
    return {"deleted": project_id}


# ---------------- Classes (per project) ----------------
@app.get("/api/classes")
def list_classes(project_id: int | None = None):
    pid = _resolve_project(project_id)
    conn = db.get_conn()
    rows = conn.execute("SELECT * FROM classes WHERE project_id=? ORDER BY name",
                        (pid,)).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        d["n_annotations"] = conn.execute(
            "SELECT COUNT(*) FROM annotations WHERE class_id=? AND status!='rejected'",
            (r["id"],)).fetchone()[0]
        out.append(d)
    conn.close()
    return out


@app.post("/api/classes")
def add_class(payload: ClassIn):
    pid = _resolve_project(payload.project_id)
    conn = db.get_conn()
    color = payload.color
    if not color:
        n = conn.execute("SELECT COUNT(*) FROM classes WHERE project_id=?", (pid,)).fetchone()[0]
        color = db.pick_color(n)
    try:
        cur = conn.execute(
            "INSERT INTO classes (project_id, name, coco_id, color, prompt) VALUES (?, ?, ?, ?, ?)",
            (pid, payload.name, payload.coco_id, color, (payload.prompt or None)),
        )
        conn.commit()
        cid = cur.lastrowid
    except Exception:
        conn.close()
        raise HTTPException(400, "class exists in this project or invalid")
    row = conn.execute("SELECT * FROM classes WHERE id=?", (cid,)).fetchone()
    conn.close()
    return dict(row)


@app.patch("/api/classes/{class_id}")
def update_class(class_id: int, patch: ClassPatch):
    sets, vals = [], []
    if patch.name is not None: sets.append("name=?"); vals.append(patch.name)
    if patch.color is not None: sets.append("color=?"); vals.append(patch.color)
    if patch.prompt is not None: sets.append("prompt=?"); vals.append(patch.prompt or None)
    if not sets:
        raise HTTPException(400, "nothing to update")
    vals.append(class_id)
    conn = db.get_conn()
    try:
        conn.execute(f"UPDATE classes SET {', '.join(sets)} WHERE id=?", vals)
        conn.commit()
    except Exception:
        conn.close()
        raise HTTPException(400, "name already exists in this project")
    row = conn.execute("SELECT * FROM classes WHERE id=?", (class_id,)).fetchone()
    conn.close()
    if not row:
        raise HTTPException(404, "no such class")
    return dict(row)


@app.delete("/api/classes/{class_id}")
def delete_class(class_id: int):
    conn = db.get_conn()
    # Annotations reference classes without ON DELETE CASCADE, so with foreign
    # keys enforced a plain class delete fails once the label is in use. Remove
    # its annotations first (the UI already warns this will happen).
    n = conn.execute("SELECT COUNT(*) FROM annotations WHERE class_id=?",
                     (class_id,)).fetchone()[0]
    conn.execute("DELETE FROM annotations WHERE class_id=?", (class_id,))
    conn.execute("DELETE FROM classes WHERE id=?", (class_id,))
    conn.commit()
    conn.close()
    return {"deleted": class_id, "annotations_removed": n}


# ---------------- Images ----------------
@app.post("/api/images")
async def upload_image(file: UploadFile = File(...),
                       source: str = "upload", split: str = "pool",
                       project_id: int | None = None):
    pid = _resolve_project(project_id)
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
        "INSERT INTO images (project_id, filename, width, height, source, split, created_at)"
        " VALUES (?,?,?,?,?,?,?)",
        (pid, file.filename, w, h, source, split, db.now()),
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
def list_images(split: str | None = None, project_id: int | None = None):
    pid = _resolve_project(project_id)
    conn = db.get_conn()
    if split:
        rows = conn.execute("SELECT * FROM images WHERE project_id=? AND split=? ORDER BY id",
                            (pid, split)).fetchall()
    else:
        rows = conn.execute("SELECT * FROM images WHERE project_id=? ORDER BY id",
                            (pid,)).fetchall()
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
    img = conn.execute("SELECT project_id FROM images WHERE id=?", (image_id,)).fetchone()
    if not img:
        conn.close()
        raise HTTPException(404, "no such image")
    # The class must belong to the same project as the image — projects own their
    # own vocabularies, so a Project A label cannot be used on a Project B image.
    cls = conn.execute("SELECT project_id FROM classes WHERE id=?",
                       (payload.class_id,)).fetchone()
    if not cls:
        conn.close()
        raise HTTPException(400, "no such class")
    if cls["project_id"] != img["project_id"]:
        conn.close()
        raise HTTPException(400, "class belongs to a different project than the image")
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


def _class_id_by_name(name: str, project_id: int):
    conn = db.get_conn()
    row = conn.execute("SELECT id FROM classes WHERE project_id=? AND name=?",
                       (project_id, name)).fetchone()
    conn.close()
    return row["id"] if row else None


def _project_of_image(row) -> int:
    return row["project_id"]


def _class_names(project_id: int) -> list[str]:
    conn = db.get_conn()
    rows = conn.execute("SELECT name FROM classes WHERE project_id=? ORDER BY name",
                        (project_id,)).fetchall()
    conn.close()
    return [r["name"] for r in rows]


def _class_prompts(project_id: int):
    """Open-vocab search texts and a map back to class ids.

    A class may carry optional `prompt` words that describe it more specifically
    for the detector (label "tumor" → prompt "brain tumor"); the detector is
    prompted with those words, but the resulting boxes are stored under the
    user's own label. Returns (search_texts, text_to_class_id). The display name
    is also kept in the map so a model that echoes the plain label still matches.
    """
    conn = db.get_conn()
    rows = conn.execute(
        "SELECT id, name, prompt FROM classes WHERE project_id=? ORDER BY name",
        (project_id,)).fetchall()
    conn.close()
    search_texts, text_to_cid = [], {}
    for r in rows:
        text = (r["prompt"] or "").strip() or r["name"]
        search_texts.append(text)
        text_to_cid[text] = r["id"]
        text_to_cid.setdefault(r["name"], r["id"])  # fall back to the plain label
    # de-duplicate while preserving order (two classes could share search words)
    seen, uniq = set(), []
    for t in search_texts:
        if t not in seen:
            seen.add(t); uniq.append(t)
    return uniq, text_to_cid


@app.get("/api/templates")
def list_templates():
    """Optional starter label sets offered when creating a project."""
    return _load_templates()


@app.get("/api/presets")
def list_presets():
    """Backwards-compatible alias for /api/templates."""
    return _load_templates()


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
    pid = _project_of_image(row)
    try:
        proposals = assist_client.detect(_image_bytes(row), row["filename"], conf, model)
    except assist_client.ModelUnavailable as e:
        raise HTTPException(503, f"model service unavailable: {e}")

    conn = db.get_conn()
    created, skipped = [], []
    t = db.now()
    for p in proposals:
        cid = _class_id_by_name(p["label"], pid)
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


@app.post("/api/images/{image_id}/detect_open")
def detect_open_vocab(image_id: int, conf: float = 0.3):
    """Open-vocabulary pre-annotation (GroundingDINO).

    The project's own labels are handed to the model as text prompts, so it
    proposes boxes for *these* classes on *any* image domain, with no training
    and no fixed vocabulary. This is what lets AI assistance generalise to new
    image types and new, user-defined classes.
    """
    row = _image_row(image_id)
    pid = _project_of_image(row)
    labels, text_to_cid = _class_prompts(pid)
    if not labels:
        raise HTTPException(400, "add at least one label to this project first")
    try:
        proposals = assist_client.detect_open(_image_bytes(row), row["filename"], labels, conf)
    except assist_client.ModelUnavailable as e:
        raise HTTPException(503, f"model service unavailable: {e}")

    conn = db.get_conn()
    created, skipped = [], []
    t = db.now()
    for p in proposals:
        cid = text_to_cid.get(p["label"]) or _class_id_by_name(p["label"], pid)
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
    return {"created": created, "skipped_unknown_classes": sorted(set(skipped)),
            "prompted_labels": labels}


@app.post("/api/projects/{project_id}/preannotate_all")
def preannotate_all(project_id: int, model: str = "coco", conf: float = 0.3,
                    only_empty: bool = True):
    """Run the detector over every image in the project in one pass and save the
    boxes as proposals. The user then just pages through and accepts/corrects —
    no per-image clicking to kick off detection."""
    pid = _resolve_project(project_id)
    labels, text_to_cid = _class_prompts(pid)
    if model == "open_vocab" and not labels:
        raise HTTPException(400, "add at least one label first")
    conn = db.get_conn()
    imgs = conn.execute("SELECT * FROM images WHERE project_id=? ORDER BY id", (pid,)).fetchall()
    have = {r["image_id"] for r in conn.execute(
        "SELECT DISTINCT a.image_id FROM annotations a JOIN images i ON a.image_id=i.id"
        " WHERE i.project_id=? AND a.status!='rejected'", (pid,))}
    conn.close()

    processed, skipped, created = 0, 0, 0
    for row in imgs:
        if only_empty and row["id"] in have:
            skipped += 1
            continue
        try:
            if model == "open_vocab":
                props = assist_client.detect_open(_image_bytes(row), row["filename"], labels, conf)
            else:
                props = assist_client.detect(_image_bytes(row), row["filename"], conf, model)
        except assist_client.ModelUnavailable as e:
            raise HTTPException(503, f"model service unavailable: {e}")
        conn = db.get_conn()
        t = db.now()
        for p in props:
            cidd = text_to_cid.get(p["label"]) or _class_id_by_name(p["label"], pid)
            if cidd is None:
                continue
            conn.execute(
                "INSERT INTO annotations (image_id, class_id, bbox, segmentation, source,"
                " confidence, status, round, created_at, updated_at) VALUES (?,?,?,?,?,?,?,?,?,?)",
                (row["id"], cidd, json.dumps(p["bbox"]), None, "proposal", p["score"],
                 "proposed", 0, t, t))
            created += 1
        conn.commit()
        conn.close()
        processed += 1
    return {"processed": processed, "skipped_images": skipped, "proposals_created": created}


@app.post("/api/queue")
def review_queue(model: str = "coco", project_id: int | None = None):
    """Active learning in the product: score every image by the detector's
    uncertainty (1 - mean of its top-3 box scores) and return image ids ordered
    most-uncertain first, so the user labels the most informative images first."""
    pid = _resolve_project(project_id)
    conn = db.get_conn()
    imgs = db.rows_to_dicts(conn.execute(
        "SELECT * FROM images WHERE project_id=? ORDER BY id", (pid,)).fetchall())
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


@app.post("/api/images/{image_id}/mask_boxes")
def mask_boxes(image_id: int, only_proposals: bool = False):
    """Turn each box annotation on this image into a SAM mask (box-prompted).

    This makes pre-annotation effectively produce masks, not just boxes: run the
    detector/open-vocab to get boxes, then one pass here fills a SAM mask for each
    box. SAM is prompted with the box, so no clicking is needed.
    """
    row = _image_row(image_id)
    conn = db.get_conn()
    q = "SELECT * FROM annotations WHERE image_id=? AND bbox IS NOT NULL"
    if only_proposals:
        q += " AND status='proposed'"
    rows = conn.execute(q, (image_id,)).fetchall()
    conn.close()
    targets = [db.parse_json_fields(dict(r), ["bbox", "segmentation"]) for r in rows]
    targets = [d for d in targets if d.get("bbox") and not d.get("segmentation")]
    if not targets:
        return {"masked": [], "count": 0, "message": "no box-only annotations to mask"}
    try:
        assist_client.embed(image_id, _image_bytes(row), row["filename"])
        conn = db.get_conn()
        masked = []
        for d in targets:
            polys = assist_client.segment(image_id, None, None, d["bbox"])
            if not polys:
                continue
            conn.execute("UPDATE annotations SET segmentation=?, updated_at=? WHERE id=?",
                         (json.dumps(polys), db.now(), d["id"]))
            masked.append(d["id"])
        conn.commit()
        conn.close()
    except assist_client.ModelUnavailable as e:
        raise HTTPException(503, f"model service unavailable: {e}")
    return {"masked": masked, "count": len(masked)}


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
def _gather(project_id: int):
    conn = db.get_conn()
    images = db.rows_to_dicts(conn.execute(
        "SELECT * FROM images WHERE project_id=?", (project_id,)).fetchall())
    classes = db.rows_to_dicts(conn.execute(
        "SELECT * FROM classes WHERE project_id=?", (project_id,)).fetchall())
    img_ids = {im["id"] for im in images}
    anns = [
        db.parse_json_fields(dict(r), ["bbox", "segmentation"])
        for r in conn.execute("SELECT * FROM annotations").fetchall()
        if r["image_id"] in img_ids
    ]
    conn.close()
    return images, anns, classes


@app.get("/api/export/coco")
def export_coco(project_id: int | None = None):
    images, anns, classes = _gather(_resolve_project(project_id))
    return JSONResponse(build_coco(images, anns, classes))


@app.get("/api/export/yolo")
def export_yolo(segmentation: bool = Query(False), project_id: int | None = None):
    images, anns, classes = _gather(_resolve_project(project_id))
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


@app.get("/api/export/voc")
def export_voc(project_id: int | None = None):
    images, anns, classes = _gather(_resolve_project(project_id))
    files = build_voc(images, anns, classes)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name, content in files.items():
            z.writestr(f"Annotations/{name}", content)
    buf.seek(0)
    return Response(
        buf.read(), media_type="application/zip",
        headers={"Content-Disposition": "attachment; filename=voc_export.zip"},
    )


@app.get("/api/export/csv")
def export_csv(project_id: int | None = None):
    images, anns, classes = _gather(_resolve_project(project_id))
    return Response(
        build_csv(images, anns, classes), media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=annotations.csv"},
    )


@app.get("/api/export/masks")
def export_masks(project_id: int | None = None):
    """Indexed-PNG segmentation masks (pixel value = class index)."""
    images, anns, classes = _gather(_resolve_project(project_id))
    files = build_mask_pngs(images, anns, classes)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name, content in files.items():
            z.writestr(f"masks/{name}" if name != "classes.txt" else name, content)
    buf.seek(0)
    return Response(
        buf.read(), media_type="application/zip",
        headers={"Content-Disposition": "attachment; filename=masks_export.zip"},
    )


@app.get("/api/export/preview")
def export_preview(project_id: int | None = None):
    """Images with their annotations drawn on — for checking and report figures."""
    images, anns, classes = _gather(_resolve_project(project_id))
    files = build_preview_jpegs(images, anns, classes, IMAGES_DIR)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name, content in files.items():
            z.writestr(f"preview/{name}", content)
    buf.seek(0)
    return Response(
        buf.read(), media_type="application/zip",
        headers={"Content-Disposition": "attachment; filename=preview_export.zip"},
    )


@app.get("/api/projects/{project_id}/health")
def project_health(project_id: int):
    """Dataset-health check (pure DB stats, no model): class balance, unreviewed
    proposals, tiny boxes, unlabeled images — things to fix before exporting."""
    pid = _resolve_project(project_id)
    conn = db.get_conn()
    images = db.rows_to_dicts(conn.execute(
        "SELECT * FROM images WHERE project_id=?", (pid,)).fetchall())
    classes = db.rows_to_dicts(conn.execute(
        "SELECT * FROM classes WHERE project_id=? ORDER BY id", (pid,)).fetchall())
    img_ids = {im["id"] for im in images}
    im_by_id = {im["id"]: im for im in images}
    anns = [
        db.parse_json_fields(dict(r), ["bbox", "segmentation"])
        for r in conn.execute("SELECT * FROM annotations").fetchall()
        if r["image_id"] in img_ids
    ]
    conn.close()

    per_class = {c["name"]: 0 for c in classes}
    labeled_img_ids: set[int] = set()
    unreviewed = 0
    tiny = 0
    name_of = {c["id"]: c["name"] for c in classes}
    TINY_PX = 8  # boxes smaller than this on a side are likely slips
    for a in anns:
        if a.get("status") == "rejected":
            continue
        if a.get("status") == "proposed":
            unreviewed += 1
        labeled_img_ids.add(a["image_id"])
        nm = name_of.get(a["class_id"])
        if nm is not None:
            per_class[nm] = per_class.get(nm, 0) + 1
        bbox = a.get("bbox")
        if bbox and (bbox[2] < TINY_PX or bbox[3] < TINY_PX):
            tiny += 1

    counts = [v for v in per_class.values()]
    confirmed = sum(1 for a in anns if a.get("status") not in ("rejected", "proposed"))
    imbalance = (max(counts) / min(counts)) if counts and min(counts) > 0 else None
    warnings = []
    unlabeled = len(images) - len(labeled_img_ids)
    if unlabeled:
        warnings.append(f"{unlabeled} image(s) have no labels yet")
    if unreviewed:
        warnings.append(f"{unreviewed} AI suggestion(s) still unreviewed")
    empty_classes = [n for n, v in per_class.items() if v == 0]
    if empty_classes:
        warnings.append(f"{len(empty_classes)} class(es) have no annotations: "
                        + ", ".join(empty_classes[:6]))
    if imbalance and imbalance >= 10:
        warnings.append(f"class imbalance is {imbalance:.0f}× (most vs least common)")
    if tiny:
        warnings.append(f"{tiny} very small box(es) (<{TINY_PX}px) — check for stray clicks")

    return {
        "images": len(images),
        "labeled_images": len(labeled_img_ids),
        "unlabeled_images": unlabeled,
        "annotations": confirmed,
        "per_class": per_class,
        "unreviewed": unreviewed,
        "tiny_boxes": tiny,
        "imbalance_ratio": round(imbalance, 1) if imbalance else None,
        "warnings": warnings,
        "ok": not warnings,
    }


@app.get("/api/projects/{project_id}/insights")
def project_insights(project_id: int):
    """A project overview: progress, class balance, box-size and
    objects-per-image distributions, and where the verified labels came from.

    All of it is read from provenance in the DB — no model is run — so it answers
    'what is in this dataset and how was it made?' rather than re-scoring a model."""
    pid = _resolve_project(project_id)
    conn = db.get_conn()
    project = conn.execute("SELECT * FROM projects WHERE id=?", (pid,)).fetchone()
    images = db.rows_to_dicts(conn.execute(
        "SELECT * FROM images WHERE project_id=?", (pid,)).fetchall())
    classes = db.rows_to_dicts(conn.execute(
        "SELECT * FROM classes WHERE project_id=? ORDER BY id", (pid,)).fetchall())
    img_ids = {im["id"] for im in images}
    im_by_id = {im["id"]: im for im in images}
    anns = [
        db.parse_json_fields(dict(r), ["bbox", "segmentation"])
        for r in conn.execute("SELECT * FROM annotations").fetchall()
        if r["image_id"] in img_ids
    ]
    done_ids = {r["image_id"] for r in conn.execute(
        "SELECT DISTINCT e.image_id FROM events e JOIN images i ON e.image_id=i.id"
        " WHERE i.project_id=? AND e.type='image_done'", (pid,))}
    ev = {r["type"]: r["n"] for r in conn.execute(
        "SELECT e.type AS type, COUNT(*) AS n FROM events e JOIN images i ON e.image_id=i.id"
        " WHERE i.project_id=? GROUP BY e.type", (pid,))}
    conn.close()

    name_of = {c["id"]: c["name"] for c in classes}
    per_class = {c["name"]: 0 for c in classes}
    by_source = {"manual": 0, "proposal": 0, "edited": 0}
    size_buckets = {"tiny": 0, "small": 0, "medium": 0, "large": 0}
    per_image_counts: dict[int, int] = {im["id"]: 0 for im in images}
    labeled_ids: set[int] = set()
    verified = 0

    for a in anns:
        if a.get("status") in ("rejected", "proposed"):
            continue
        verified += 1
        labeled_ids.add(a["image_id"])
        per_image_counts[a["image_id"]] = per_image_counts.get(a["image_id"], 0) + 1
        nm = name_of.get(a["class_id"])
        if nm is not None:
            per_class[nm] = per_class.get(nm, 0) + 1
        src = a.get("source", "manual")
        by_source[src] = by_source.get(src, 0) + 1
        im = im_by_id.get(a["image_id"])
        bbox = a.get("bbox")
        if im and bbox:
            share = (bbox[2] * bbox[3]) / max(1.0, im["width"] * im["height"])
            if share < 0.01:
                size_buckets["tiny"] += 1
            elif share < 0.05:
                size_buckets["small"] += 1
            elif share < 0.25:
                size_buckets["medium"] += 1
            else:
                size_buckets["large"] += 1

    # objects-per-image histogram over buckets
    opi = {"0": 0, "1": 0, "2–3": 0, "4–10": 0, "11+": 0}
    for im in images:
        n = per_image_counts.get(im["id"], 0)
        key = "0" if n == 0 else "1" if n == 1 else "2–3" if n <= 3 else "4–10" if n <= 10 else "11+"
        opi[key] += 1

    done = len(done_ids)
    in_progress = len(labeled_ids - done_ids)
    new = len(images) - len(labeled_ids | done_ids)
    ai = by_source.get("proposal", 0) + by_source.get("edited", 0)
    accepts, rejects = ev.get("accept", 0), ev.get("reject", 0)
    reviewed = accepts + rejects

    warnings = []
    no_obj = len(images) - len(labeled_ids)
    if no_obj:
        warnings.append(f"{no_obj} of {len(images)} images have no verified objects")
    counts = [v for v in per_class.values() if v]
    if counts and max(counts) / min(counts) >= 10:
        warnings.append(f"class imbalance is {max(counts)/min(counts):.0f}× (most vs least common)")
    empties = [n for n, v in per_class.items() if v == 0]
    if empties:
        warnings.append(f"{len(empties)} class(es) have no verified objects: " + ", ".join(empties[:6]))

    return {
        "project": {"id": pid, "name": project["name"] if project else "Project"},
        "images": len(images),
        "done": done,
        "verified_objects": verified,
        "classes": len(classes),
        "ai_share": round(ai / verified, 3) if verified else 0.0,
        "progress": {"done": done, "in_progress": in_progress, "new": new},
        "per_class": per_class,
        "box_size": size_buckets,
        "objects_per_image": opi,
        "source_split": {"manual": by_source.get("manual", 0), "ai": ai},
        "accept_rate": round(accepts / reviewed, 3) if reviewed else None,
        "proposals_reviewed": reviewed,
        "warnings": warnings,
    }


# ---------------- Frontend ----------------
@app.get("/", response_class=HTMLResponse)
def landing():
    return (BASE / "static" / "index.html").read_text()


@app.get("/app", response_class=HTMLResponse)
def annotator():
    return (BASE / "static" / "app.html").read_text()


@app.get("/projects", response_class=HTMLResponse)
def projects_page():
    return (BASE / "static" / "projects.html").read_text()


@app.get("/metrics", response_class=HTMLResponse)
def metrics_page():
    return (BASE / "static" / "metrics.html").read_text()


@app.get("/insights", response_class=HTMLResponse)
def insights_page():
    return (BASE / "static" / "insights.html").read_text()


app.mount("/static", StaticFiles(directory=BASE / "static"), name="static")
