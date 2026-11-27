# Markr: An AI-Assisted Image Annotation Platform

**AI Vision project report — SRH Hochschule Heidelberg**
Author: simranamesar · Date: November 2026

> Draft. Figures marked ⟨TODO⟩ are filled from the full-data datalab run.
> Current numbers are from a first run on a ~239-image subset of NEU-DET.

## Abstract

Markr is a local, web-based image-annotation tool that supports manual and
AI-assisted labeling of bounding boxes and polygon masks, and **measures how
much the assistance saves**. A detector proposes boxes that the user accepts,
edits or rejects; the Segment Anything Model (SAM) turns a click into a mask.
The tool is evaluated on industrial surface-defect detection (NEU-DET): a
COCO-pretrained detector scores mAP@0.5 = 0.000 on defects and, after
fine-tuning inside the tool's own loop, reaches mAP@0.5 = ⟨0.474 on subset;
TODO full⟩. Detection quality rises monotonically with the amount of
human-corrected data, demonstrating a model-in-the-loop "data engine" at student
scale. All models run locally in our own code; no annotation tool was forked or
wrapped, and no hosted model API is used.

## 1. Problem and target users

Labeling images with boxes and masks is slow and tedious, and for specialized
domains it also needs expertise. Surveys report that the large majority of
computer-vision teams find annotation painful and that a large share of labeled
data is never used. Commercial platforms (Scale, V7, Encord, SuperAnnotate) are
sales-led or priced per seat; open-source tools (CVAT, Label Studio) are free
but require ML engineering to attach models, and — crucially — **none publish a
measured speed-up with a stated method**.

**Target user:** a solo ML practitioner, student or small lab building a
detection/segmentation dataset of a few hundred to a few thousand images,
without a budget for managed labeling, who wants the data to stay on their own
machine. Markr targets the gap between "free but manual" and "assisted but
expensive", and makes the effort saving an explicit, reproducible number.

## 2. Features and why each one helps

| Feature | What it does | Why it helps the user |
|---|---|---|
| Manual box + polygon tools | Draw, edit, delete, undo on a canvas | The baseline; always available, fully offline |
| Detector pre-annotation | A model proposes boxes; user accepts/edits/rejects | Removes the "blank image" cost; user verifies instead of drawing |
| SAM click-to-mask | One click → a mask (encoder cached, decoder per click) | Masks are the slowest label; a click replaces many polygon vertices |
| Provenance tracking | Every annotation tagged manual / AI-proposed / edited | Needed to measure how much the AI actually contributed |
| Effort logging | Time, clicks, accept/edit/reject per image, per mode | Turns "faster" into a measured number |
| Use-case presets + model selector | Templates (everyday objects, defects…) set classes + model | One general tool configured per task; swap COCO ↔ fine-tuned model live |
| Study mode | Fixed image list, shown class, locked mode | Lets a non-expert run the manual-vs-assisted timing fairly |
| Review queue | Orders images by detector uncertainty | Active learning in the product: label the most informative images first |
| Confidence slider | Threshold for pre-annotation proposals | Trade precision vs recall of proposals to taste |
| Metrics view | Charts training / improve-loop / active-learning results in-app | See the model improving without leaving the tool |
| Keyboard shortcuts | b/p/m tools, a pre-annotate, arrows to page images | Faster labeling |
| Export | COCO JSON (boxes + masks), YOLO (boxes/masks) | Standard formats; the exported dataset is a deliverable |

Design precedents (reported in the literature, not copied): the SAM data engine
(model pre-labels → human verifies → retrain), confidence-gated proposals, and a
split between a heavy per-image encoder and a light per-click decoder.

## 3. System architecture and AI integration

Two services so the heavy GPU dependencies are isolated and the app stays usable
in manual mode if the model service is down:

```
Browser (landing / + annotator /app, vanilla JS + canvas)
   │  HTTP / JSON (relative URLs — works behind a proxy)
api service (FastAPI) ── SQLite + images on disk
   │  HTTP
model service (FastAPI + PyTorch, GPU/CPU auto)
   ├─ /detect  image, model   → box proposals (detector registry)
   ├─ /embed   image          → cache SAM image embedding
   ├─ /segment image_id+prompt→ mask polygon (SAM via Hugging Face)
   └─ /models · /health
```

- **Data model (SQLite):** images, classes, annotations (bbox, segmentation,
  source, confidence, status, round), and an events table (one row per action)
  that is the basis of the effort study.
- **Detector registry:** `coco` plus any fine-tuned `weights/*.pth`, selectable
  per request — this is how a fine-tuned defect model is served without a restart.
- **Presets:** a config of use-case templates; the annotator reads `?preset=` and
  sets the class list, the active model and the default tool.
- Everything runs locally; the browser only talks to the api service.

## 4. Model choices and fine-tuning

| Role | Model | Why |
|---|---|---|
| Box proposals | torchvision **Faster R-CNN (ResNet50-FPN)**, COCO-pretrained | Strong, well-documented, permissive; clearly a library + weights run in our own code |
| Click-to-mask | **SAM (ViT-B)** via Hugging Face Transformers | Class-agnostic, zero-shot; one model covers every segmentation use case |
| Rejected | SAM 3; YOLO as default | SAM 3 is gated, custom-licensed and GPU-heavy; YOLO (Ultralytics, AGPL) kept optional pending confirmation |

**Fine-tuning (the improve-loop).** We replace Faster R-CNN's COCO head with a
6-class defect head and fine-tune on NEU-DET (SGD, lr 0.005, momentum 0.9,
horizontal-flip augmentation, a fixed held-out split never trained on). The same
code runs the improve-loop, training on growing fractions of the labeled data and
re-measuring on the fixed holdout.

## 5. Evaluation

### 5.1 Detector quality — fine-tuning (mAP, pycocotools)

| Round | Model | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|---|
| 0 | COCO-pretrained (defects unseen) | 0.000 | 0.000 |
| 1 | fine-tuned (12 epochs) | **0.474** ⟨subset; TODO full-data⟩ | 0.138 |

The COCO detector detects **no** defects (they are not COCO classes), so the
"before" is a true zero. Fine-tuning inside the tool lifts it to a usable
detector. (COCO numbers for everyday classes are not "unseen" and are reported
separately as a sanity check.)

### 5.2 Improve-loop — mAP vs amount of labeled data

| Labeled fraction | Train images | mAP@0.5 |
|---|---|---|
| 10% | 19 | 0.146 |
| 25% | 47 | 0.188 |
| 50% | 95 | 0.217 |
| 100% | 191 | 0.241 ⟨8 epochs; re-run at 12⟩ |

Monotonic improvement: more human-corrected labels → better model. This is a
small-scale analogue of the SAM data engine. See `improve_loop.png`. ⟨replace
with full-data, 12-epoch curve⟩

### 5.3 Active learning — uncertainty vs random

`scripts/active_learning.py` compares labeling the most-uncertain images first
(1 − mean top-k box score) against random, retraining and re-measuring on a fixed
holdout each round. On the current ~239-image subset (seed 20, +20/round, 8
epochs, single seed) the two curves overlap and are noisy — uncertainty leads at
some rounds (0.137 vs 0.080 at n=20; 0.247 vs 0.223 at n=60) but not
consistently. **Finding: inconclusive at this scale**; a reliable comparison
needs the full dataset, more epochs and averaging over several seeds. ⟨re-run on
full data; insert active_learning.png⟩

### 5.4 Detector architecture comparison

`scripts/compare_models.py`, same split (⟨subset; re-run on full data⟩):

| Architecture | mAP@0.5 | mAP@0.5:0.95 | params | train time |
|---|---|---|---|---|
| **Faster R-CNN (ours)** | **0.402** | 0.109 | 41.3M | 102 s |
| RetinaNet v2 | 0.189 | 0.046 | 36.5M | 94 s |

Faster R-CNN clearly outperforms RetinaNet on this small-object defect task at a
similar cost, justifying it as Markr's default detector. SAM ViT-B vs a lighter
variant is compared via `eval/sam_noc.py` with different `MARKR_SAM_MODEL`.

### 5.5 SAM mask quality — simulated clicks ⟨TODO⟩

Protocol (RITM): first click at the object's interior centre, each next click at
the largest error region, up to 20. Report mIoU after 1/3/5 clicks and NoC@0.85 /
NoC@0.90 on a set with mask ground truth (Severstal / COCO). Script: `eval/sam_noc.py`.

### 5.4 Effort saved — manual vs assisted ⟨TODO⟩

Protocol: Markr study mode, manual vs assisted on disjoint images, counterbalanced;
log seconds/clicks per image and final IoU vs ground truth; report median/IQR,
speed-up ratio and a paired test. Started n=1 (domain-faithful: defect labeling
uses a few trained inspectors), extendable to ~3 non-experts via study mode.
Anchors from literature: SAM 34 s → 14 s per mask; extreme clicking ~7 s vs 34.5 s
per box; Fluid Annotation / Benenson ~3×. Script: `eval/effort_report.py`.

### 5.5 Failure cases

- The COCO detector mislabels out-of-distribution images (observed: an airplane
  labeled "backpack"). Motivates fine-tuning and a confidence threshold.
- ⟨add from runs: low-contrast crazing, inclusion vs patches confusion, thin
  scratches where SAM masks bleed⟩

## 6. Limitations

- Detection mAP is reported on a held-out split of NEU-DET; generalization to
  other steel/defect sources is not yet tested (an out-of-distribution set is
  future work).
- The effort study begins at n=1; it is stated as a domain-faithful choice and is
  extendable, but it is not a large user study.
- SAM runs at ViT-B for speed; a larger SAM would give better masks at higher cost.
- The tool is image-only (per the brief) and single-user by design.

## 7. References

Models & datasets: SAM (Kirillov et al., 2023); SAM 2 (Ravi et al., 2024);
Faster R-CNN (Ren et al., 2015); COCO (Lin et al., 2014); NEU-DET (Song & Yan);
Severstal Steel Defect Detection (Kaggle, 2019). Libraries: FastAPI, PyTorch,
torchvision, Hugging Face Transformers, OpenCV, pycocotools, Pillow, NumPy.
⟨add full citations, URLs and licences⟩

No existing annotation tool was forked, wrapped or configured; all models are
downloaded and run in our own code; no hosted model API is used.
