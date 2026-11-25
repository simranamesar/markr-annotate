# Markr — Experiment Log

Living record of what we tried, what worked, what didn't, and why. Feeds the
report's evaluation and limitations sections. Newest entries at the top of each list.

Project: AI-assisted image annotation platform (AI Vision exam, SRH Heidelberg).
Deadline: 30 Nov 2026. Author: simranamesar.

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

## What didn't work (and the fix)

| Date | Tried | What happened | Root cause | Fix / status |
|---|---|---|---|---|
| 25 Nov | `pip install torch --index-url download.pytorch.org/whl/cpu` | 403 Forbidden | that host is blocked by the dev sandbox proxy | installed plain `torch`/`torchvision` from PyPI instead |
| 25 Nov | Download Faster R-CNN COCO weights in sandbox | 403 Forbidden (download.pytorch.org) | sandbox network allowlist | not a code bug — weights download on datalab; validated code path with random weights |
| 25 Nov | Download SAM weights from Hugging Face in sandbox | 403 Forbidden (huggingface.co) | sandbox network allowlist | same — runs on datalab; `/weights` volume caches after first pull |
| 22 Nov | Store planning docs in the Claude project | write refused: project over size limit | project storage full | keep `docs/experiment-log.md`, plan, market research as repo/workspace files |

## Failure cases to collect (for the report)
_(fill during evaluation: small defects, low-contrast crazing, occlusion, wrong
class from the COCO-pretrained detector on defect images, poor SAM mask on thin
scratches)_

## Open ideas / next
- Fine-tune the detector on NEU-DET corrected labels (improve-loop round 1), re-run mAP.
- Confidence-sorted review queue (annotate most-uncertain images first).
- Grounding DINO text-prompt boxes (stretch).
- Boundary metric for mask edge quality.

## Runtime verification done in the dev sandbox (CPU, no GPU)
- backend imports, 27 routes, 7/7 pytest green.
- landing `/`, annotator `/app`, static assets, `/api/model/health` all 200/handled.
- detector + SAM Python APIs import and the detector forward pass runs.
- NOT runnable here: real weight downloads, GPU inference, end-to-end detect/segment — all deferred to datalab.
