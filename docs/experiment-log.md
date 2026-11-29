# Markr — Experiment Log

Living record of what we tried, what worked, what didn't, and why. Feeds the
report's evaluation and limitations sections. Newest entries at the top of each list.

Project: AI-assisted image annotation platform (AI Vision exam, SRH Heidelberg).
Deadline: 30 Nov 2026. Author: simranamesar.

---

## 27 Nov — UI/UX round: colours, project management, power tools

Added, all verified headless (Playwright, no console errors) and 8/8 tests green:
- **Persisted class colours** — `classes.color` column + default palette; colour
  picker per label (live recolour, optimistic redraw); colour used on canvas,
  class picker chip, label list and annotation list. Stable across sessions/exports.
- **Project management in-app** — topbar project switcher (＋ new / ✎ rename),
  `PATCH /api/projects`, `PATCH /api/classes` (rename + recolour), and a
  **project dashboard** (`/projects`) with per-project image/label/annotation
  counts, a labeled-progress bar, quick COCO export, rename and delete.
- **Label editing** — rename (click), recolour, delete-with-confirm, live
  per-label annotation counts (`n_annotations` from the server).
- **Annotation power tools** — "proposals only" filter, **Accept all / Reject
  all**, click a list item to select + highlight-pulse the box on canvas,
  confidence shown per proposal.
- **Faster labelling** — number keys 1–9 pick a class; image **thumbnails** in
  the left panel (replacing `#id` text) with annotation-count badges.

## 27 Nov — Scope pivot: general-purpose platform (professor clarification)

**What changed.** The professor clarified the tool must be a *general-purpose*
annotation platform (Roboflow-like): any image domain, user-defined labels per
project (not hard-coded), and AI assistance that generalises to new image types
and new classes. Our build was already general in its core (DB-driven labels,
any-image upload, COCO/YOLO export), but two things fell short and are now fixed.

**Worked / done:**
- **Removed all hard-coded labels.** `db.py` no longer seeds 27 COCO classes;
  `presets.json` auto-injection deleted. Added a `projects` table; `classes` and
  `images` are scoped by `project_id` (labels unique *within* a project). A fresh
  project starts with an empty, user-owned vocabulary. Verified by tests
  (`test_no_seed_classes`, `test_user_defined_labels_per_project`) — 8/8 green.
- **Open-vocabulary assist (GroundingDINO)** — the "generalises to new classes"
  requirement. New `model/app/open_vocab.py` + `/detect_open`; the backend feeds
  the project's own labels as text prompts and maps detected phrases back to the
  exact user label. `IDEA-Research/grounding-dino-tiny` default (CPU-friendly),
  `-base` via `MARKR_OPENVOCAB_MODEL` on GPU. Pure-logic tests pass; real weight
  download deferred to Mac/datalab (blocked in sandbox, like SAM).
- **UI:** project create/resume on the landing (blank default + editable starter
  templates); a Labels panel in the annotator to add/remove your own labels;
  model selector surfaces "open-vocab (your labels)"; Pre-annotate branches to
  `/detect_open`. Rendered + exercised headless (Playwright) — labels add via UI,
  no console errors.

**Reframing (nothing wasted):** the NEU-DET steel-defect fine-tune (0→0.777
mAP@0.5) is now presented as the *case study* for the optional per-project
fine-tuning tier, not the product's identity. All training/AL/comparison results
still stand.

**Why GroundingDINO over OWL-ViT:** stronger zero-shot on uncommon/descriptive
labels (the exact new-domain case), and via HF `AutoModelForZeroShotObjectDetection`
it wires up with the same effort as OWL-ViT and SAM.

---

## Decisions (locked)

| Date | Decision | Why |
|---|---|---|
| 22 Nov | Name **Markr**; tagline "mark it, measure it, export it" | short, product-like |
| 22 Nov | Boxes **and** masks; manual **and** AI-assisted | brief + user |
| 22 Nov | Stack: FastAPI + vanilla-JS canvas; SQLite; Docker Compose | simple, hostable, our own code |
| 22 Nov | Detector = torchvision Faster R-CNN by default; YOLO only if professor approves | avoids AGPL/"ask-first" risk; swap behind an interface |
| 22 Nov | SAM click-to-mask via Hugging Face transformers | allowed (lib + weights, run in our code) |
| 22 Nov | Reject SAM 3 | 848M params, gated, custom licence, GPU-heavy |
| 25 Nov | Domain = **industrial defects**, hybrid | strong improve-loop story; COCO baseline as safety |
| 25 Nov | Data: NEU-DET primary (6 classes, boxes) + Severstal for mask metrics + COCO baseline | masks via our SAM tool; honest mask GT from Severstal |
| 25 Nov | Study: n=1 now, scale to ~3; **study mode shows class + locks mode** | lets non-experts label without defect knowledge |
| 25 Nov | Two-page UI: landing (`/`) + annotator (`/app`); "precision instrument" design | user wants a polished product; hero to come |
| 25 Nov | Separate `model` service (torch) from `api` service | isolates heavy deps; app stays usable if model down |

Rule compliance: all models run locally in our own code; no hosted APIs; no
forking/wrapping existing annotation tools (CVAT, Label Studio, X-AnyLabeling,
Autodistill, etc. are reference-only). Open item: ask professor about Ultralytics
and the official `sam2` package before relying on either.

---

## What worked

| Date | Tried | Result | Why it worked |
|---|---|---|---|
| 25 Nov | Phase-1 API + canvas UI (upload, box/polygon, edit, export, effort log) | 7/7 tests pass; COCO export validated by pycocotools | small explicit schema; our own conversion code |
| 25 Nov | Detector forward+postprocess (torchvision Faster R-CNN) | runs; returns valid proposal structure on a dummy image | standard torchvision API |
| 25 Nov | SAM + torchvision API check against installed transformers 5.24 | `get_image_embeddings`, `post_process_masks`, weights enum all present | API stable across the major version |
| 25 Nov | Graceful model-offline handling | `/api/model/health` returns `available:false`; UI shows "model offline", manual mode works | api↔model decoupled over HTTP with try/except |
| 25 Nov | Two-service Docker Compose (api + model) with CPU default + GPU override file | compose config written; healthcheck + weight-cache volume | keeps one image for CPU/GPU via `MARKR_DEVICE=auto` |
| 26 Nov | Deploy on datalab (Jupyter/GPU), no Docker, two uvicorn services | `/health` device=cuda, `/api/model/health` available=true, UI HTML served | bare uvicorn + relative URLs; GPU picked up by `MARKR_DEVICE=auto` |
| 26 Nov | Fine-tune training pipeline (`det_common.py`, `train_detector.py`, `improve_loop.py`) | dataset→train→pycocotools mAP validated end-to-end on fake data (CPU, untrained) | standard torchvision detection training; reused across trainer + experiment |
| 26 Nov | Detector serving loads a fine-tuned custom-class checkpoint | builds a K+1 head from `class_names` before `load_state_dict` | matches the trainer's save format |
| 26 Nov | Hardened SAM segmenter to the documented HF pattern | cache embedding + PIL image; inject `image_embeddings=`; pop sizes before forward | robust across transformers versions; fixes the fragile dummy-image path |
| 27 Nov | Use-case presets + "new project" template gallery (Scale-Studio-style) + runtime model selector | 6 presets served; defect classes auto-seeded; gallery on landing; model dropdown; graceful when model offline | config-driven presets.json + multi-detector registry; general tool, many use cases |
| 27 Nov | Multi-detector registry in the model service | serves `coco` + any `weights/*.pth` by name; `/detect?model=` picks | one app can switch COCO vs fine-tuned defect model with no restart |

## What didn't work (and the fix) — continued

| Date | Tried | What happened | Root cause | Fix |
|---|---|---|---|---|
| 27 Nov | AI assist on bare-metal Mac | `Read-only file system: '/weights'` on first SAM/detector call | config forced HF/torch cache to `/weights` (writable only in the Docker volume, not at the Mac FS root) | only override the cache when `MARKR_WEIGHTS_DIR` is set (Docker); otherwise use the default `~/.cache`. This was the real cause of "assist doesn't work". |

## What didn't work (and the fix)

| Date | Tried | What happened | Root cause | Fix / status |
|---|---|---|---|---|
| 25 Nov | `pip install torch --index-url download.pytorch.org/whl/cpu` | 403 Forbidden | that host is blocked by the dev sandbox proxy | installed plain `torch`/`torchvision` from PyPI instead |
| 25 Nov | Download Faster R-CNN COCO weights in sandbox | 403 Forbidden (download.pytorch.org) | sandbox network allowlist | not a code bug — weights download on datalab; validated code path with random weights |
| 25 Nov | Download SAM weights from Hugging Face in sandbox | 403 Forbidden (huggingface.co) | sandbox network allowlist | same — runs on datalab; `/weights` volume caches after first pull |
| 22 Nov | Store planning docs in the Claude project | write refused: project over size limit | project storage full | keep `docs/experiment-log.md`, plan, market research as repo/workspace files |

## Results — FULL DATA (27 Nov, 1800 images, 1440 train / 360 holdout)

**Headline — detector fine-tuning (12 epochs, best epoch 9):**
| Round | Model | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|---|
| 0 | COCO-pretrained | 0.000 | 0.000 |
| 1 | fine-tuned (best) | **0.777** | 0.415 |
Training curve (mAP@0.5): 0.741@3, 0.772@6, 0.777@9, 0.772@12.

**Model comparison (12 ep):** Faster R-CNN **0.775** / 0.420 (41.3M, 740s) vs RetinaNet **0.648** / 0.317 (36.5M, 680s) → Faster R-CNN default justified.

**Active learning (seed 40, +40/round, 8 ep) — NEGATIVE result:** uncertainty UNDER-performs random.
| n | 40 | 80 | 120 | 160 | 200 |
|---|---|---|---|---|---|
| random | 0.104 | 0.278 | 0.364 | 0.510 | 0.457 |
| uncertainty | 0.094 | 0.185 | 0.269 | 0.280 | 0.331 |
Interpretation: early confidence unreliable; uncertainty over-selects hard/redundant crops + skews class balance. Use uncertainty for the review queue (surface errors), random/stratified for seeding. Good honest finding for the report.

Still to run (optional): SAM NoC/mIoU (needs mask GT, Severstal), effort study (study mode).

---
### Earlier subset run (239 images) — superseded by full-data above, kept for reference

Detector fine-tuning (Faster R-CNN, 191 train / 48 holdout):
| Round | Model | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|---|
| 0 | COCO-pretrained (defects unseen) | 0.000 | 0.000 |
| 1 | fine-tuned, 12 epochs | **0.474** | 0.138 |

Improve-loop (mAP@0.5 vs labeled fraction, 8 epochs each):
| fraction | train imgs | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|---|
| 0.10 | 19 | 0.146 | 0.032 |
| 0.25 | 47 | 0.188 | 0.040 |
| 0.50 | 95 | 0.217 | 0.050 |
| 1.00 | 191 | 0.241 | 0.058 |

Takeaways: (1) 0.000 → 0.474 confirms the COCO detector is blind to defects and fine-tuning fixes it;
(2) monotonic rise with data = the improve-loop works. Caveats: n small (subset), improve-loop at
8 epochs underperforms the 12-epoch headline → re-run improve-loop at 12 epochs + on full data.

Model comparison (subset, 12 epochs): Faster R-CNN mAP@0.5 **0.402** vs RetinaNet **0.189**
(41.3M/102s vs 36.5M/94s) → justifies Faster R-CNN as default.

Active learning (subset, noisy, single seed): uncertainty vs random curves overlap
(unc 0.137/0.135/0.247/0.179/0.203 vs rand 0.080/0.149/0.223/0.171/0.216 at n=20..100).
Finding: inconclusive at this scale — needs full data + seed averaging.

Still to run: full-data re-train (re-run prepare_neu_det FIRST), SAM NoC/mIoU (Severstal), effort study (study mode).

## Failure cases (for the report)
- **26 Nov — COCO detector labels an airplane as "backpack"** (observed in the
  demo). The generic COCO-pretrained detector misfires on out-of-distribution or
  ambiguous images. Fixes we apply: raise the confidence threshold, and fine-tune
  on the real classes. This is the motivating evidence for why pretrained-only is
  not enough and the improve-loop matters. (Label mapping verified correct:
  idx 5 = airplane, 27 = backpack — it's a model error, not a bug.)
- _(to collect during evaluation: small/low-contrast crazing, occlusion, poor SAM
  mask on thin scratches, detector confusion between inclusion vs patches)_

## The experiment plan (for max-grade evaluation)
1. **Round 0 baseline:** pretrained-head detector on NEU-DET holdout → mAP≈0 (defects unseen).
2. **Fine-tune** (`train_detector.py`) → **Round 1** mAP on the same holdout. The jump is the headline.
3. **Improve-loop** (`improve_loop.py`): mAP vs labeled-data fraction (0.1/0.25/0.5/1.0) → curve + plot.
4. **SAM NoC/mIoU** (`sam_noc.py`): simulated-click mask quality (needs mask GT, e.g. Severstal).
5. **Effort study** (`effort_report.py`): manual vs assisted via study mode.
6. Serve the fine-tuned weights (`MARKR_DETECTOR_WEIGHTS`) so the app's Pre-annotate works on defects.

## Open ideas / next
- Fine-tune the detector on NEU-DET corrected labels (improve-loop round 1), re-run mAP.
- Confidence-sorted review queue (annotate most-uncertain images first).
- ~~Grounding DINO text-prompt boxes (stretch).~~ **Done 27 Nov** — now the
  default open-vocab assist (`/detect_open`).
- Boundary metric for mask edge quality.

## Runtime verification done in the dev sandbox (CPU, no GPU)
- backend imports, 27 routes, 7/7 pytest green.
- landing `/`, annotator `/app`, static assets, `/api/model/health` all 200/handled.
- detector + SAM Python APIs import and the detector forward pass runs.
- NOT runnable here: real weight downloads, GPU inference, end-to-end detect/segment — all deferred to datalab.
