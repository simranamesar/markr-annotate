# Markr — AI-Assisted Image Annotation Platform

*Mark it. Measure it. Export it.*

A local web app for labeling images with bounding boxes and polygon masks,
**manually or with AI assistance**, that **logs its own effort** so it can
measure how much the assistance saves. Built for a solo ML practitioner or
student building a small detection/segmentation dataset without a labeling
budget.

> Exam project for *AI Vision* (SRH Hochschule Heidelberg). The annotation UI,
> data model, API, export and evaluation are written from scratch. Pretrained
> models and open-source libraries are used as building blocks and cited; no
> existing annotation tool is forked or wrapped, and no hosted model API is
> used. All models run locally in our own code.

## Status

| Phase | Scope | State |
|---|---|---|
| 1 | Manual annotation (box + polygon), upload, persistence, COCO/YOLO export, effort logging | **done** |
| 2 | AI assist: detector pre-annotation + SAM click-to-mask (GPU model service) | next |
| 3 | Evaluation harness (mAP, IoU, NoC) and improve-loop (fine-tune on corrections) | planned |

## Quick start

### With Docker (one command)
```bash
docker compose up
```
Then open http://localhost:8000

### Without Docker
```bash
cd backend
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```
Then open http://localhost:8000

## Usage
1. Upload one or more images (left panel).
2. Pick a class, choose **Box** or **Polygon**.
   - Box: drag. Polygon: click points, then **Enter** or double-click to close.
3. Select an annotation to delete it; **Undo** removes the last one.
4. Export from the right panel: **COCO JSON** (boxes + masks), **YOLO** (boxes or masks).
5. The **Mode** selector (Manual / AI-assisted) tags effort events so manual and
   assisted work can be compared.

## Project layout
```
backend/
  app/
    main.py      FastAPI app: UI + REST API + export endpoints
    db.py        SQLite schema + 27-class COCO subset seed
    models.py    request/response schemas
    export.py    COCO JSON + YOLO txt writers (our own conversion)
    assist.py    AI-assist interface (Detector/Segmenter) implemented in phase 2
    static/      vanilla-JS canvas annotation UI
  tests/         pytest API + export tests (COCO validated via pycocotools)
docker-compose.yml
```

## Data model (SQLite)
- `images(id, filename, width, height, source, split)`
- `classes(id, name, coco_id)` — 27-class COCO subset, extensible to all 80
- `annotations(id, image_id, class_id, bbox, segmentation, source, confidence, status, round)`
  — `source` is `manual | proposal | edited` (annotation provenance)
- `events(id, image_id, annotation_id, type, mode, t_start, t_end, clicks, vertices)`
  — one row per action, the basis of the effort study

## Reproducing the evaluation
Evaluation scripts land in `eval/` in phase 3 (simulated-click NoC@85/90 and
mIoU for SAM; mAP@0.5 / mAP@0.5:0.95 for the detector via `pycocotools`; and
manual-vs-assisted time/click analysis from the `events` table).

## Tests
```bash
cd backend && pytest -q
```

## References
Models, datasets and libraries will be cited here and in the report: SAM / SAM 2
(segmentation assist), a torchvision detector (box proposals), COCO and
Open Images (data), FastAPI, PyTorch, torchvision, Pillow, pycocotools.
See the project's experiment log for what was tried and why.
