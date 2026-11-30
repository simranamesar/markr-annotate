# Markr — AI-Assisted Image Annotation Platform

*Mark it. Measure it. Export it.*

A local, **general-purpose** web app for labeling images of any domain with
bounding boxes and polygon masks, **manually or with AI assistance**, that
**logs its own effort** — timing and provenance per annotation — so annotation
can be analysed (a provenance record, not a validated general speed-up). You
define your own labels per project (nothing is hard-coded), and the AI assist
generalises to them: open-vocabulary detection proposes boxes for your labels on
unseen domains and classes (quality varies with domain and prompt), SAM turns
clicks into masks, and you can optionally fine-tune a
project-specific detector. Built for a solo ML practitioner or small lab building
a detection/segmentation dataset — with an in-depth fine-tuning case study on
industrial surface defects.

> Exam project for *AI Vision* (SRH Hochschule Heidelberg). The annotation UI,
> data model, API, export, study mode and evaluation are written from scratch.
> Open-source libraries and pretrained models are used as building blocks and
> cited; no existing annotation tool is forked or wrapped, and no hosted model
> API is used — every model is downloaded and run locally in our own code.

![The Markr annotator — colour-coded user-defined labels, confirmed boxes alongside a dashed AI proposal awaiting one-click review, the proposal filter and accept/reject tools, and the live AI scorecard and dataset-health read-outs.](docs/figures/02_annotator.png)

## What it does
- **Your own labels, per project** — projects start empty; you create, rename and
  delete labels in the UI (optionally pre-filled from an editable template).
- **Manual annotation** — draw boxes and polygons, edit, undo, delete.
- **Open-vocabulary pre-annotation** — your labels are sent to GroundingDINO as
  text prompts, so it proposes boxes for *your* classes on unseen domains,
  zero-shot (quality varies with domain and prompt).
- **AI pre-annotation (fine-tuned)** — load a project-specific detector and it
  proposes boxes you accept, edit or reject.
- **SAM click-to-mask** — click an object, get a mask; the image embedding is
  computed once and cached so each click only runs the light decoder.
- **Effort logging** — time, clicks and review actions per image, per mode.
- **Study mode** — a fixed image list with a shown target class and a locked
  mode, so a non-expert can take part in the manual-vs-assisted timing.
- **Export** — COCO JSON (boxes + masks), YOLO (boxes or masks), Pascal VOC,
  indexed PNG masks, a CSV table, and annotated-image JPEGs.
- **Insights & dataset health** — a per-project overview (class balance, box-size
  and per-image distributions, label provenance) with pre-export checks.

Landing page and the project Insights dashboard:

![Markr landing page](docs/figures/01_landing.png)

![Project Insights dashboard](docs/figures/03_insights.png)

## Architecture
```
Browser (landing /  +  annotator /app, vanilla JS + canvas)
   │  HTTP / JSON
api service (FastAPI)  ──  SQLite + images on disk  (./data volume)
   │  HTTP
model service (FastAPI + PyTorch, GPU/CPU)
   ├─ /detect_open image, labels → zero-shot boxes for your labels (GroundingDINO)
   ├─ /detect      image, model  → box proposals (torchvision Faster R-CNN / fine-tuned)
   ├─ /embed       image         → cache SAM image embedding
   ├─ /segment     image_id+clicks → mask polygon (SAM via Hugging Face)
   └─ /health · /models
```
The two services are separate so the heavy GPU dependencies are isolated and the
app stays usable in manual mode if the model service is down.

## Quick start

### Local (CPU), Docker
```bash
python scripts/fetch_weights.py   # one-time: download the fine-tuned detector into ./weights
docker compose up --build         # → http://localhost:8000
```
The pretrained models (GroundingDINO, SAM) download themselves on first use and
cache in the mounted `./weights` volume. The **fine-tuned `neu_det` detector** is a
binary checkpoint that is *not* committed to Git (`*.pth` is ignored), so
`fetch_weights.py` pulls it from the published Hugging Face model repo into
`./weights` — which docker-compose mounts into the model service at `/weights`, the
directory the detector registry scans. Skip this step and the app still runs fully
(manual + open-vocabulary + SAM); only the `neu_det` option in the model selector
needs the checkpoint.

### Datalab (GPU)
Needs the NVIDIA Container Toolkit on the host.
```bash
git clone <your-repo-url> && cd markr
python scripts/fetch_weights.py   # fine-tuned detector into ./weights
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build
```
Configure via `.env` (see `.env.example`).

### Without Docker (dev)
```bash
make dev-api        # api on :8000
make dev-model      # model service on :9000 (install torch first; see model/requirements.txt)
make test           # backend tests
```

## Data (industrial defects)
```bash
# 1. convert a NEU-DET mirror to Markr's COCO format
python scripts/prepare_neu_det.py --src /path/to/NEU-DET --out data/neu_det_coco
# 2. load it into a running Markr as ground truth
python scripts/load_dataset.py --coco data/neu_det_coco/annotations.json \
    --images data/neu_det_coco/images --source neu_det --split holdout
```
NEU-DET and Severstal are not bundled (licensing) — download them yourself and
cite them. See `docs/experiment-log.md` for the data plan and rationale.

## Evaluation
See [`eval/README.md`](eval/README.md): detector mAP, SAM NoC/mIoU (simulated
clicks), and the manual-vs-assisted effort report. All reproducible from scripts.

## Project layout
```
backend/   api service: UI (landing + annotator), REST API, export, study, tests
model/     model service: detector + SAM, Dockerfile (PyTorch base)
scripts/   dataset prepare + load
eval/      mAP, NoC/mIoU, effort report
docs/      experiment log (what we tried, what worked, why)
docker-compose.yml + docker-compose.gpu.yml
```

## Tests
```bash
cd backend && pytest -q      # 8 tests; COCO export validated with pycocotools
```

## References
To cite in the report: SAM / SAM 2 (Kirillov et al. 2023; Ravi et al. 2024),
torchvision Faster R-CNN (Ren et al. 2015), COCO (Lin et al. 2014), NEU-DET
(Song & Yan), Severstal Steel Defect Detection (Kaggle 2019), and the libraries
FastAPI, PyTorch, torchvision, Hugging Face Transformers, OpenCV, pycocotools.
Full model/dataset licences and citations belong in the report's references.
