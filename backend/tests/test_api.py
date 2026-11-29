"""API tests: upload, annotate, event logging, and export round-trips.

Exports are validated by loading them back with pycocotools, so a green test
suite is evidence the exported dataset deliverable is well-formed.
"""
import io
import json
import os
import tempfile

import pytest
from PIL import Image
from fastapi.testclient import TestClient


@pytest.fixture()
def client(tmp_path, monkeypatch):
    # Point the app at a throwaway data dir so tests never touch real data.
    monkeypatch.setenv("ANNOTATE_DATA", str(tmp_path))
    import importlib
    from app import db
    db.DB_PATH = tmp_path / "test.db"
    import app.main as main
    importlib.reload(main)
    main.DATA = tmp_path
    main.IMAGES_DIR = tmp_path / "images"
    main.IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    db.DB_PATH = tmp_path / "test.db"
    db.init_db()
    return TestClient(main.app)


def _png_bytes(w=64, h=48, color=(120, 200, 80)):
    buf = io.BytesIO()
    Image.new("RGB", (w, h), color).save(buf, format="PNG")
    return buf.getvalue()


def _make_class(client, name="widget"):
    return client.post("/api/classes", json={"name": name}).json()["id"]


def test_no_seed_classes(client):
    # Labels are not hard-coded: a fresh project starts empty.
    r = client.get("/api/classes")
    assert r.status_code == 200
    assert r.json() == []


def test_user_defined_labels_per_project(client):
    # User creates their own labels in the default project.
    for name in ["lesion", "tumor"]:
        assert client.post("/api/classes", json={"name": name}).status_code == 200
    assert {c["name"] for c in client.get("/api/classes").json()} == {"lesion", "tumor"}

    # A second project has an independent label set.
    p2 = client.post("/api/projects", json={"name": "Street", "labels": ["car", "bus"]}).json()
    names2 = {c["name"] for c in client.get(f"/api/classes?project_id={p2['id']}").json()}
    assert names2 == {"car", "bus"}
    assert "lesion" not in names2


def test_upload_and_dimensions(client):
    r = client.post("/api/images",
                    files={"file": ("x.png", _png_bytes(100, 70), "image/png")})
    assert r.status_code == 200
    body = r.json()
    assert body["width"] == 100 and body["height"] == 70
    # file is retrievable
    assert client.get(f"/api/images/{body['id']}/file").status_code == 200


def test_reject_non_image(client):
    r = client.post("/api/images",
                    files={"file": ("x.png", b"not an image", "image/png")})
    assert r.status_code == 400


def test_annotation_crud(client):
    img = client.post("/api/images",
                      files={"file": ("a.png", _png_bytes(), "image/png")}).json()
    cls = _make_class(client)

    # create box
    a = client.post(f"/api/images/{img['id']}/annotations",
                    json={"class_id": cls, "bbox": [5, 5, 20, 15]}).json()
    assert a["bbox"] == [5, 5, 20, 15]
    assert a["source"] == "manual"

    # create polygon
    client.post(f"/api/images/{img['id']}/annotations",
                json={"class_id": cls, "bbox": [0, 0, 30, 30],
                      "segmentation": [[0, 0, 30, 0, 30, 30]]})

    anns = client.get(f"/api/images/{img['id']}/annotations").json()
    assert len(anns) == 2

    # update then delete
    client.put(f"/api/annotations/{a['id']}",
               json={"class_id": cls, "bbox": [1, 1, 10, 10], "source": "edited"})
    anns = client.get(f"/api/images/{img['id']}/annotations").json()
    assert any(x["source"] == "edited" for x in anns)

    client.delete(f"/api/annotations/{a['id']}")
    assert len(client.get(f"/api/images/{img['id']}/annotations").json()) == 1


def test_event_logging_and_stats(client):
    img = client.post("/api/images",
                      files={"file": ("a.png", _png_bytes(), "image/png")}).json()
    client.post("/api/events", json={
        "image_id": img["id"], "type": "image_done", "mode": "manual",
        "t_start": 0.0, "t_end": 12.0, "clicks": 4})
    client.post("/api/events", json={
        "image_id": img["id"], "type": "image_done", "mode": "assisted",
        "t_start": 0.0, "t_end": 5.0, "clicks": 1})
    stats = {s["mode"]: s for s in client.get("/api/stats").json()}
    assert round(stats["manual"]["avg_seconds"]) == 12
    assert round(stats["assisted"]["avg_seconds"]) == 5


def test_coco_export_is_valid(client, tmp_path):
    img = client.post("/api/images",
                      files={"file": ("a.png", _png_bytes(64, 64), "image/png")}).json()
    cls = _make_class(client)
    client.post(f"/api/images/{img['id']}/annotations",
                json={"class_id": cls, "bbox": [4, 4, 20, 20],
                      "segmentation": [[4, 4, 24, 4, 24, 24, 4, 24]]})
    coco = client.get("/api/export/coco").json()
    assert coco["images"] and coco["annotations"] and coco["categories"]

    # load with pycocotools to prove the structure is standard
    from pycocotools.coco import COCO
    p = tmp_path / "coco.json"
    p.write_text(json.dumps(coco))
    c = COCO(str(p))
    assert len(c.getImgIds()) == 1
    ann = c.loadAnns(c.getAnnIds())[0]
    assert ann["area"] > 0
    assert ann["bbox"] == [4, 4, 20, 20]


def test_yolo_export_zip(client):
    img = client.post("/api/images",
                      files={"file": ("a.png", _png_bytes(100, 100), "image/png")}).json()
    cls = _make_class(client)
    client.post(f"/api/images/{img['id']}/annotations",
                json={"class_id": cls, "bbox": [10, 10, 50, 50]})
    r = client.get("/api/export/yolo?segmentation=false")
    assert r.status_code == 200
    import zipfile
    z = zipfile.ZipFile(io.BytesIO(r.content))
    assert "classes.txt" in z.namelist()
    label = next(n for n in z.namelist() if n.endswith(".txt") and "classes" not in n)
    line = z.read(label).decode().strip()
    # normalised centre of [10,10,50,50] in a 100x100 image = 0.35,0.35,0.5,0.5
    parts = line.split()
    assert abs(float(parts[1]) - 0.35) < 1e-3
    assert abs(float(parts[3]) - 0.50) < 1e-3
