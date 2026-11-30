# Markr: An AI-Assisted Image Annotation Platform

**AI Vision project report — SRH Hochschule Heidelberg**
Author: simranamesar · Date: November 2026

## Public links (required deliverables)

1. **Source code (GitHub):** https://github.com/simranamesar/markr-annotate
2. **Annotated dataset (Hugging Face, COCO + images):** https://huggingface.co/datasets/samesar/markr-annotated-dataset
3. **Models (Hugging Face):**
   - *Fine-tuned by us (our model-training contribution):* defect detector — Faster R-CNN head retrained on NEU-DET, 0→0.778 mAP@0.5 — https://huggingface.co/samesar/markr-neu-det-detector (`weights/neu_det.pth`)
   - *Pretrained building blocks, downloaded and run locally:* SAM (click-to-mask) https://huggingface.co/facebook/sam-vit-base · GroundingDINO (open-vocab) https://huggingface.co/IDEA-Research/grounding-dino-tiny · Faster R-CNN / RetinaNet — torchvision COCO backbones

## Abstract

Markr is a local, web-based, **general-purpose** image-annotation platform. It
is not built around any fixed dataset or label set: a user uploads images of any
domain, defines their own labels per project, and gets AI assistance that
generalises to those labels. Three assist tiers, strongest-generalising first:
**open-vocabulary detection** (GroundingDINO) proposes boxes for the user's own
label names, zero-shot, on any image; **SAM** turns a click into a mask,
class-agnostically; and an optional **per-project fine-tuned detector** can be
trained from the user's own annotations when a domain needs it. Every annotation
is timed and counted, so the tool also **measures how much the assistance saves**.

As a case study for the fine-tuning tier, we evaluate on industrial
surface-defect detection (NEU-DET, 1,800 images, 6 classes): a COCO-pretrained
detector scores **mAP@0.5 = 0.000** on defects and, after fine-tuning inside the
tool, reaches **mAP@0.5 = 0.777** (mAP@0.5:0.95 = 0.415). Faster R-CNN (0.775)
outperforms RetinaNet (0.648) on this task. A pool-based active-learning
experiment finds that, at this scale, uncertainty sampling does **not** beat
random — a negative result we analyse. Used to label a defect dataset in the
tool, the fine-tuned detector produced **91% of the boxes at one click each**
(100% proposal accept rate). All models are downloaded and run locally in our own
code; no annotation tool was forked or wrapped, and no hosted model API is used.

## Contributions

This project is deliberately evaluated on two independent fronts, so it stands on
each even if the other is set aside:

1. **A general-purpose, domain-agnostic tool (systems + generalisation).** No
   labels are hard-coded; each project defines its own vocabulary, and the default
   assist is open-vocabulary — GroundingDINO proposes boxes for the user's own
   label names on domains and classes it was never trained on, with SAM for masks.
   This is what makes the assistance generalise rather than being tied to one
   dataset.
2. **A detector we trained and evaluated ourselves (applied ML).** We replace a
   COCO detector's head and fine-tune it on the user's own labels, then measure it
   properly: a fixed held-out split, mAP@0.5 of **0.000 → 0.777**, per-class AP, a
   Faster R-CNN vs RetinaNet comparison, a data-scaling curve, and a pool-based
   active-learning study that returns an honest **negative** result. This is the
   model-training-and-evaluation contribution, delivered as the tool's optional
   "specialise on your domain" tier (the NEU-DET case study, §4–5).
3. **A measured effort result (empirical).** Provenance and event logging turn
   "the AI helped" into numbers — AI share of the final dataset, proposal accept
   rate, and clicks saved (§5.6) — which annotation tools typically assert but do
   not quantify.

Axes 1 and 2 are complementary by design: the open-vocabulary tier covers *any*
domain out of the box, and the fine-tuned tier is where a user — and this report —
demonstrates training and evaluating a model when a domain warrants it.

## 1. Problem and target users

Labeling images with boxes and masks is slow and tedious, and for specialized
domains it also needs expertise — data annotation is widely cited as one of the
main bottlenecks in applied computer-vision projects. Commercial platforms
(Scale, V7, Encord, SuperAnnotate) are sales-led or priced per seat; open-source
tools (CVAT, Label Studio) are free but require ML engineering to attach models,
and — crucially — **none publish a measured speed-up with a stated method**.

**Target user:** a solo ML practitioner, student or small lab building a
detection/segmentation dataset of a few hundred to a few thousand images,
without a budget for managed labeling, who wants the data to stay on their own
machine. Markr targets the gap between "free but manual" and "assisted but
expensive", and makes the effort saving an explicit, reproducible number.

**Scope — a general-purpose tool.** Markr is deliberately domain-agnostic, like
Roboflow or CVAT. No labels are hard-coded in the source: a project starts with
an empty vocabulary and the user defines their own labels (optionally pre-filled
from an editable starter template). Each project owns its own label set, so a
user can run a street-scene project and a medical-imaging project side by side.
Crucially, the AI assistance still helps on domains and classes it was never
trained on — this is what the open-vocabulary tier provides (§4). The NEU-DET
defect work below is one *case study* of the optional fine-tuning tier, not the
product's purpose.

## 2. Features and why each one helps

![The Markr annotator: user-defined, colour-coded labels; confirmed boxes (mug, book, ball) alongside a dashed AI proposal ("pen ?82%") awaiting one-click review; the proposal filter and accept/reject tools; and the live AI scorecard and dataset-health read-outs in the right panel.](figures/02_annotator.png)


| Feature | What it does | Why it helps the user |
|---|---|---|
| Projects + user-defined labels | Each project owns its own label set; labels created/edited/deleted in the UI | Not tied to any dataset; labels are never hard-coded |
| Manual box + polygon tools | Draw, edit, delete, undo on a canvas | The baseline; always available, fully offline |
| Open-vocabulary pre-annotation | Your own labels → boxes, zero-shot, on any image (GroundingDINO) | AI assistance that generalises to new domains and new classes, no training |
| Detector pre-annotation | A fixed/fine-tuned model proposes boxes; user accepts/edits/rejects | Removes the "blank image" cost once a project-specific model exists |
| SAM click-to-mask | One click → a mask (encoder cached, decoder per click) | Masks are the slowest label; a click replaces many polygon vertices |
| Provenance tracking | Every annotation tagged manual / AI-proposed / edited | Needed to measure how much the AI actually contributed |
| Effort logging | Time, clicks, accept/edit/reject per image, per mode | Turns "faster" into a measured number |
| Starter templates + model selector | Optional editable label sets; swap detector (open-vocab ↔ COCO ↔ fine-tuned) live | One general tool configured per task, never locked to one |
| Study mode | Fixed image list, shown class, locked mode | Lets a non-expert run the manual-vs-assisted timing fairly |
| Review queue | Orders images by detector uncertainty | Active learning in the product: label the most informative images first |
| Confidence slider | Threshold for pre-annotation proposals | Trade precision vs recall of proposals to taste |
| AI scorecard | In-app: AI-share of the final dataset, proposal accept rate, manual-vs-AI source split | Measures how much the AI actually contributed, from provenance |
| Per-label search words | A label can carry alternate open-vocab words (label "tumor" → prompt "brain tumor") | Short labels map to more detectable phrases without changing the user's vocabulary |
| Insights + dataset health | A project overview (class balance, box-size and per-image distributions, label provenance) plus pre-export checks | Answers "what's in my dataset and is it ready to export?" with no model run |
| Metrics view | Charts training / improve-loop / active-learning results in-app | See the model improving without leaving the tool |
| Keyboard shortcuts | b/p/m tools, a pre-annotate, arrows to page images | Faster labeling |
| Export | COCO JSON (boxes + masks), YOLO (boxes/masks), Pascal VOC, indexed PNG masks, CSV table, annotated-image JPEGs | Standard formats for any training pipeline; the exported dataset is a deliverable |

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
   ├─ /detect_open image, labels → zero-shot boxes for the caller's labels (GroundingDINO)
   ├─ /detect      image, model   → box proposals (fixed/fine-tuned detector registry)
   ├─ /embed       image          → cache SAM image embedding
   ├─ /segment     image_id+prompt→ mask polygon (SAM via Hugging Face)
   └─ /models · /health
```

- **Data model (SQLite):** `projects`, then `classes` and `images` scoped by
  `project_id` (labels are unique *within* a project, not globally), annotations
  (bbox, segmentation, source, confidence, status, round), and an events table
  (one row per action) that is the basis of the effort study. No labels are
  seeded — a new project's vocabulary is empty until the user defines it.
- **Open-vocabulary assist:** `/detect_open` receives the project's own label
  names as text prompts, so proposals generalise to any domain with no training.
- **Detector registry:** `coco` plus any fine-tuned `weights/*.pth`, selectable
  per request — this is how a project-specific model is served without a restart.
- **Starter templates:** an optional config of editable label sets, copied into a
  project only when the user picks one at creation; never injected on their own.
- Everything runs locally; the browser only talks to the api service.

## 4. Model choices and fine-tuning

| Role | Model | Why |
|---|---|---|
| Open-vocab box proposals | **GroundingDINO** (tiny/base) via Hugging Face Transformers | Zero-shot detection from text label prompts — generalises to any domain and any user-defined class with no training; the key to a general-purpose assist |
| Click-to-mask | **SAM (ViT-B)** via Hugging Face Transformers | Class-agnostic, zero-shot; one model covers every segmentation use case |
| Project-specific box proposals | torchvision **Faster R-CNN (ResNet50-FPN)**, COCO-pretrained, fine-tunable | Strong, permissive library + weights run in our own code; fine-tune a head on the user's own labels when a domain needs higher accuracy than zero-shot |
| Rejected | SAM 3; YOLO as default | SAM 3 is gated, custom-licensed and GPU-heavy; YOLO (Ultralytics, AGPL) kept optional pending confirmation |

**How the assist generalises.** The default pre-annotation path is
open-vocabulary: Markr hands GroundingDINO the project's own label names as text
prompts and maps each detected phrase back to the exact user label, so boxes
appear for *these* classes on *any* image — a fresh project on a never-seen
domain gets useful proposals immediately, with no fixed vocabulary and no
training step. SAM complements it for masks (also zero-shot). Only when a user
wants higher accuracy on a specific domain do they train the optional
project-specific detector (the NEU-DET case study below) — assistance degrades
gracefully from "trained model" to "zero-shot open-vocab" to "manual", and the
tool is fully usable at every tier.

**Fine-tuning — our own trained model (the improve-loop).** The fine-tuned
detector is this project's core applied-ML contribution: we train and evaluate it
ourselves rather than only orchestrating pretrained models. We replace Faster
R-CNN's COCO head with a 6-class defect head and fine-tune on NEU-DET (SGD, lr
0.005, momentum 0.9, horizontal-flip augmentation, a fixed held-out split never
trained on). The same code runs the improve-loop, training on growing fractions of
the labeled data and re-measuring on the fixed holdout. Everything needed to
reproduce it — split, training script, checkpoint and metrics — is in the repo;
the full evaluation of this model is §5.

## 5. Evaluation

Dataset: NEU-DET, 1,800 images, 6 defect classes, 1,440 train / 360 held-out
(the holdout is never trained on). Metric: COCO mAP via pycocotools.

### 5.1 Detector quality — fine-tuning (headline)

| Round | Model | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|---|
| 0 | COCO-pretrained (defects unseen) | **0.000** | 0.000 |
| 1 | fine-tuned (best, epoch 9) | **0.777** | 0.415 |

The COCO detector detects **no** defects (they are not COCO classes), so the
"before" is a true zero. Fine-tuning inside the tool lifts it to a strong
detector. Training converges smoothly (holdout mAP@0.5 by epoch: 0.741 @3,
0.772 @6, 0.777 @9, 0.772 @12); the best checkpoint (epoch 9) is saved and served.
(The saved checkpoint re-evaluated with `per_class_ap.py` scores 0.778 overall —
the 0.777/0.778 difference is eval-run rounding, not a second model.)

**Per-class breakdown** (`scripts/per_class_ap.py`, same holdout). Overall mAP
hides large per-defect differences:

| class | AP@0.5 | AP@0.5:0.95 | GT boxes |
|---|---|---|---|
| scratches | 0.960 | 0.593 | 132 |
| patches | 0.919 | 0.597 | 131 |
| inclusion | 0.857 | 0.421 | 195 |
| pitted_surface | 0.827 | 0.463 | 81 |
| rolled-in_scale | 0.668 | 0.287 | 140 |
| crazing | 0.435 | 0.145 | 146 |
| **overall** | **0.778** | **0.418** | — |

The spread is wide: well-defined, high-contrast defects with clear boundaries —
**scratches** (0.960) and **patches** (0.919) — are nearly solved, while
**crazing** (0.435) is by far the hardest. That is expected: crazing is a faint,
low-contrast network of hairline cracks spread across the surface, so its extent
is ambiguous and axis-aligned boxes fit it poorly; **rolled-in scale** (0.668) is
hard for the same reason. The gap is not a data-imbalance artifact — crazing has
146 GT boxes, more than patches (131) — it is genuine visual difficulty. The
mAP@0.5:0.95 column shows the same ranking but lower absolute values, i.e. even
when the model finds a defect, tight localization of the diffuse classes is hard.
This directly motivates the failure cases in §5.7 and suggests crazing /
rolled-in scale as the priority for more labeled data or a segmentation head.

### 5.2 Data scaling — mAP vs amount of labeled data

From the random-sampling arm of the active-learning run (fixed holdout, 8 epochs):

| Labeled images | 40 | 80 | 120 | 160 | 200 |
|---|---|---|---|---|---|
| mAP@0.5 | 0.104 | 0.278 | 0.364 | 0.510 | 0.457 |

Detection quality rises steeply with the first few hundred human-labeled images
(the 160→200 dip is run-to-run variance at 8 epochs), a small-scale analogue of
the SAM data engine: each batch the human corrects makes the model better.

### 5.3 Active learning — uncertainty vs random (a negative result)

`scripts/active_learning.py` compares labeling the most-uncertain images first
(1 − mean top-k box score) against random, retraining and re-measuring on the
fixed holdout each round (seed 40, +40/round, 8 epochs):

| Labeled images | 40 | 80 | 120 | 160 | 200 |
|---|---|---|---|---|---|
| random | 0.104 | 0.278 | 0.364 | **0.510** | 0.457 |
| uncertainty | 0.094 | 0.185 | 0.269 | 0.280 | 0.331 |

**Uncertainty sampling did not beat random — it was consistently worse** (at 160
images, 0.280 vs 0.510). This is a real, if counter-intuitive, result. Likely
causes, consistent with the active-learning literature: (1) early in training the
model's confidence is unreliable, so "most uncertain" is noise; (2) uncertainty
sampling over-selects hard, ambiguous or redundant defect crops and can skew
class balance, whereas random sampling keeps the batch representative. It is a
known failure mode of naive pool-based uncertainty sampling. Takeaway for Markr's
review queue: order by uncertainty to surface likely model errors for the human
to check, but **seed training sets by random/stratified sampling**, not pure
uncertainty.

### 5.4 Detector architecture comparison

`scripts/compare_models.py`, same split (1,440 train / 360 holdout, 12 epochs):

| Architecture | mAP@0.5 | mAP@0.5:0.95 | params | train time |
|---|---|---|---|---|
| **Faster R-CNN (ours)** | **0.775** | 0.420 | 41.3M | 740 s |
| RetinaNet v2 | 0.648 | 0.317 | 36.5M | 680 s |

Faster R-CNN clearly outperforms RetinaNet on this small-object defect task at a
similar cost, justifying it as Markr's default detector. SAM ViT-B vs a lighter
variant is compared via `eval/sam_noc.py` with different `MARKR_SAM_MODEL`.

### 5.5 SAM mask quality — simulated clicks (a second negative result)

We evaluate SAM click-to-mask quantitatively on a domain with mask ground truth:
60 Severstal steel-defect images (`scripts/severstal_to_coco.py` converts the
Kaggle RLE masks to COCO). The RITM simulated-click protocol
(`eval/sam_noc.py`) places the first click at the mask's interior centre and each
next click at the largest error region, up to 20, measuring IoU after each
(56 defect masks):

| metric | value |
|---|---|
| mIoU @ 1 click | 0.238 |
| mIoU @ 3 clicks | 0.280 |
| mIoU @ 5 clicks | 0.293 |
| NoC@0.85 / NoC@0.90 | 20 / 20 (cap) |
| masks reaching 0.90 IoU within 20 clicks | 0 / 56 |

**Zero-shot SAM transfers poorly to steel surface defects** — mIoU stays below 0.3
and no mask reaches 0.85 IoU even after 20 clicks. This is expected and
informative: SAM was trained to segment well-bounded natural objects, whereas
these defects are thin, low-contrast, diffuse and often span the full 1600-px
width with no clear boundary for clicks to snap to, so extra clicks add little.
Two honesty caveats: (1) the GT groups all same-class regions in an image into one
instance, so a single click cannot cover disjoint regions — a per-connected-
component eval would raise the absolute numbers but not the conclusion; (2) the GT
masks are polygon-approximated.

**Takeaway.** SAM is the right tool for the general-purpose / natural-image assist
(its design), but industrial defect segmentation needs a domain-specific model —
the same lesson as the detector (COCO→fine-tune). It also argues for **box-prompted
SAM** (Markr's "Masks from boxes") over bare point clicks, and for a trained
segmentation head as future work. This stands as a useful limit of the pretrained
segmentation tier, honestly measured rather than assumed.

### 5.6 Effort saved — manual vs assisted

This is the second half of the evaluation: does the AI assistance actually save
annotation effort? We measure it inside the tool rather than by stopwatch.

We labeled the 12 NEU-DET defect images in the tool with the fine-tuned
`neu_det` model, in Markr's study mode (manual vs AI-assisted), and measure the
effort from the provenance log (`eval/effort_report.py --project N`).

**Primary metric — interaction count (timer-independent).**

| | value |
|---|---|
| final boxes in the dataset | 115 |
| from the AI (accepted proposals) | **105 (91%)** |
| drawn by hand | 10 |
| proposal accept rate | **100%** (105/105, 0 rejected) |
| interaction cost | ~230 clicks fully manual vs ~125 assisted (**1.8× fewer**) |

On these defect images the fine-tuned detector proposed 105 correct boxes, every
one accepted with a single click, so **91% of the dataset was produced by the AI**
and the human effort collapsed to one-click confirmations plus 10 hand-drawn
misses. A manual box costs a click-drag (two corners); an accepted proposal costs
one click — hence ~1.8× fewer interactions overall, and the heavier the image, the
larger the saving. The 100% accept rate reflects the detector's strength on this
domain (0.78 mAP): the assistance is only this cheap when the model is accurate,
which is exactly the fine-tuning payoff. The in-app **AI scorecard** shows the
same figures live.

![The project Insights page: headline counts, labeling progress, class balance, object-size and labels-per-image distributions, how each label was made (hand vs AI-then-confirmed), and pre-export checks — all computed from label provenance, no model run.](figures/03_insights.png)


**Why count, not wall-clock.** Markr also logs per-image seconds, but on a single
short, single-annotator session the median is dominated by a couple of images
left open while the model warmed up, so the second-level numbers are not
trustworthy at this scale. The count-based measure above is the honest,
reproducible one. A larger timed multi-annotator study is future work (see
Limitations). Literature anchors: interactive tools cut per-object effort ~2–3×
(e.g. SAM ~34 s → ~14 s per mask).

### 5.7 Failure cases

- The COCO detector mislabels out-of-distribution images (observed: an airplane
  labeled "backpack"). Motivates fine-tuning and a confidence threshold.
- The fine-tuned detector's hardest cases are low-contrast *crazing* and the
  visually similar *inclusion* vs *patches* classes, where the per-class AP is
  lowest (§5.1); thin *scratches* are also where zero-shot SAM masks bleed into the
  background, which is why masks on this domain use box prompts rather than a bare
  click (§5.5).

## 6. Limitations

- Detection mAP is reported on a held-out split of NEU-DET; generalization to
  other steel/defect sources is not yet tested (an out-of-distribution set is
  future work).
- The effort study uses a single annotator (within-subject, counterbalanced); it
  is domain-faithful and reproducible but not a large multi-user study.
- SAM runs at ViT-B for speed; a larger SAM would give better masks at higher
  cost. More fundamentally, zero-shot SAM segments steel defects poorly (§5.5) —
  masks on this domain need box prompts or a trained segmentation head.
- The tool is image-only (per the brief) and single-user by design.

## 6.1 Licensing and reusability

Every model and library Markr runs is under a **permissive** licence — GroundingDINO
and SAM are Apache-2.0, and the torchvision detectors (Faster R-CNN, RetinaNet) are
BSD-3-Clause. No component carries a copyleft (e.g. GPL/AGPL) obligation. This is a
deliberate choice with a practical consequence: the tool, the model we fine-tune,
and the datasets it exports can be used, modified and shipped — including in closed
or commercial settings — without the whole surrounding codebase having to be
released under the same terms. It keeps the "exported dataset" and the fine-tuned
weights unencumbered, so a downstream user's training pipeline inherits no licence
constraint from the annotation step. (Permissively licensed detectors were chosen
over the popular but AGPL-licensed YOLO family for exactly this reason.)

## 7. References

**Models (pretrained, downloaded and run locally):**
- Liu et al., "Grounding DINO: Marrying DINO with Grounded Pre-Training for Open-Set Object Detection," arXiv:2303.05499, 2023. Weights: `IDEA-Research/grounding-dino-tiny` (Apache-2.0), https://huggingface.co/IDEA-Research/grounding-dino-tiny
- Kirillov et al., "Segment Anything," ICCV 2023, arXiv:2304.02643. Weights: `facebook/sam-vit-base` (Apache-2.0), https://huggingface.co/facebook/sam-vit-base
- Ren et al., "Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks," NeurIPS 2015, arXiv:1506.01497. Implementation: torchvision `fasterrcnn_resnet50_fpn` (BSD-3-Clause).
- Lin et al., "Focal Loss for Dense Object Detection" (RetinaNet), ICCV 2017, arXiv:1708.02002. Implementation: torchvision `retinanet_resnet50_fpn_v2` (BSD-3-Clause).

**Datasets:**
- Song & Yan, "A noise robust method based on completed local binary patterns for hot-rolled steel strip surface defects," Applied Surface Science, 2013. NEU-DET, IEEE DataPort DOI 10.21227/j84r-f770.
- Lin et al., "Microsoft COCO: Common Objects in Context," ECCV 2014, arXiv:1405.0312.
- Severstal: Steel Defect Detection, Kaggle, 2019, https://www.kaggle.com/c/severstal-steel-defect-detection (mask ground truth for the SAM evaluation, §5.5).

**Libraries:** FastAPI (MIT), PyTorch & torchvision (BSD-3-Clause), Hugging Face
Transformers (Apache-2.0), pycocotools (BSD-2-Clause), OpenCV (Apache-2.0),
Pillow (HPND/MIT-CMU), NumPy (BSD-3-Clause).

**Our artifacts:** source code https://github.com/simranamesar/markr-annotate ;
fine-tuned detector https://huggingface.co/samesar/markr-neu-det-detector ;
annotated dataset https://huggingface.co/datasets/samesar/markr-annotated-dataset

No existing annotation tool was forked, wrapped or configured; all models are
downloaded and run in our own code; no hosted model API is used.
