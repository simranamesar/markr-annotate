# Markr: An AI-Assisted Image Annotation Platform

**AI Vision project report — SRH Hochschule Heidelberg**
Author: simranamesar · Date: November 2026

## Public links (required deliverables)

All three are public; no access request is needed.

**1. Source code (GitHub)**
<https://github.com/simranamesar/markr-annotate>

**2. Annotated dataset (Hugging Face, COCO + images)** — **2,037 images**, 9,743 boxes, 6 classes, AI-annotated by the tool's fine-tuned detector. Composition: the canonical NEU-DET object-detection benchmark is 1,800 images (6 classes × 300), which is the split used for the §5 evaluation (1,440 train / 360 held-out); the export is the *complete* image folder of our downloaded NEU-DET mirror, whose extra ~237 files were not de-duplicated or separately verified, so the dataset is best read as "every image the tool annotated," with the 1,800-image split as the evaluation set.
<https://huggingface.co/datasets/samesar/markr-annotated-dataset>

**3. Models (Hugging Face)**

- *Fine-tuned by us (our model-training contribution)* — Faster R-CNN head retrained on NEU-DET, 0.000→0.777 mAP@0.5 on the held-out split (`weights/neu_det.pth`):
  <https://huggingface.co/samesar/markr-neu-det-detector>
- *Pretrained building blocks, downloaded and run locally* — SAM (click-to-mask) <https://huggingface.co/facebook/sam-vit-base> and GroundingDINO (open-vocab) <https://huggingface.co/IDEA-Research/grounding-dino-tiny>; Faster R-CNN / RetinaNet are torchvision COCO backbones.

## Abstract

Markr is a local, web-based, **general-purpose** image-annotation platform. It
is not built around any fixed dataset or label set: a user uploads images of any
domain, defines their own labels per project, and gets AI assistance that
generalises to those labels. Three assist tiers, strongest-generalising first:
**open-vocabulary detection** (GroundingDINO) proposes boxes for the user's own
label names, zero-shot, on previously unseen domains and classes (detection
quality varies with the domain, the objects and the prompt); **SAM** turns a click
into a mask, class-agnostically; and an optional **per-project fine-tuned detector**
can be trained from the user's own annotations when a domain needs it. Every
annotation is logged with timing and provenance information, enabling analysis of
AI contribution and annotation effort.

As a case study for the fine-tuning tier, we evaluate on industrial
surface-defect detection (NEU-DET, 1,800 images, 6 classes): a Faster R-CNN model
with a COCO-pretrained backbone and a newly-initialised six-class defect head
scores **mAP@0.5 = 0.000** before training and, after fine-tuning inside the tool,
reaches **mAP@0.5 = 0.777** (mAP@0.5:0.95 = 0.415). Faster R-CNN (0.775)
outperforms RetinaNet (0.648) on this task. A pool-based active-learning
experiment finds that, at this scale, uncertainty sampling does **not** beat
random — a negative result we analyse. In a single-annotator **pilot study**
(§5.6, a between-image design), the fine-tuned detector produced **98% of the boxes
in the assisted condition** (105 of 107), each accepted with one click — a pilot
provenance result, not a validated general speed-up. All models are downloaded and run locally in our own
code; no annotation tool was forked or wrapped, and no hosted model API is used.

## Contributions

**Central contribution.** *An AI-assisted annotation platform that combines
general-purpose pretrained models with domain-specific fine-tuning, and measures
the effect of AI assistance on annotation effort.* Everything else supports one of
its three parts, in this order of weight:

1. **The working platform (primary).** A general-purpose, domain-agnostic tool: no
   labels are hard-coded, each project defines its own vocabulary, and the default
   assist is open-vocabulary — GroundingDINO proposes boxes for the user's own
   label names on domains and classes it was never trained on, with SAM for masks.
   This is what makes the assistance generalise rather than being tied to one
   dataset.
2. **The fine-tuning and model-evaluation pipeline (applied ML).** We replace a
   COCO detector's head and fine-tune it on the user's own labels, then measure it
   on a fixed held-out split: mAP@0.5 of **0.000 → 0.777**, per-class AP, and a
   Faster R-CNN vs RetinaNet comparison (§5.1, §5.4). This is the model-training-and-
   evaluation contribution, delivered as the tool's optional "specialise on your
   domain" tier (the NEU-DET case study, §4–5).
3. **The measured annotation-effort result (empirical, pilot).** Provenance and
   event logging turn "the AI helped" into numbers — AI share, proposal precision
   and interaction count — in a pilot study (§5.6) whose scope is stated plainly.

Two further experiments are **supporting**, not headline, and are reported as
exploratory: a pool-based **active-learning** study that returns an honest negative
result (§5.3), and a **SAM** failure analysis on out-of-distribution defects (§5.5).
The open-vocabulary tier (part 1) covers any domain out of the box; the fine-tuned
tier (part 2) is where this report demonstrates training and evaluating a model.

## 1. Problem and target users

Labeling images with boxes and masks is slow and tedious, and for specialized
domains it also needs expertise — data annotation is widely cited as one of the
main bottlenecks in applied computer-vision projects. Mature platforms cover this
well: CVAT is open-source with auto-annotation from pretrained models; Label Studio
is open-source with AI assistance via ML backends you connect and host yourself;
Roboflow is a hosted platform with built-in AI labeling, dataset analytics and
model training. Markr does **not** compete with these on breadth — it is a focused
student project. Its one distinguishing emphasis is that it **measures the effect of
the assistance** (a reproducible manual-vs-assisted comparison, §5.6); we are not
aware of a general-purpose tool that ships such a measurement as a built-in feature,
though that is a claim about what is published, not a claim that these tools are
slower.

**Feature positioning (for orientation, not a benchmark).** Capabilities of the
mature tools are summarised from their current public documentation (Oct–Nov 2026);
Markr is a single-developer project and far smaller in scope.

| Capability | Markr | CVAT | Label Studio | Roboflow |
|---|---|---|---|---|
| Manual boxes + polygons | Yes | Yes | Yes | Yes |
| User-defined labels | Yes | Yes | Yes | Yes |
| AI pre-annotation | Yes (built-in) | Yes (pretrained auto-annotation) | Via connected ML backend | Yes (built-in) |
| Open-vocabulary / text-prompt labeling | Yes (GroundingDINO) | Partial (SAM-based tools) | Via backend | Yes (Auto Label) |
| Fine-tune a model in-workflow | Yes (case study) | No (export then train) | No | Yes (hosted training) |
| Runs fully local, permissive licence | Yes | Yes (self-host) | Yes (self-host) | No (hosted, credit-metered) |
| Built-in measured manual-vs-assisted effort | Yes (pilot) | Not a built-in feature | Not a built-in feature | Not a built-in feature |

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

**Demonstrated vs. intended generalisation (stated plainly).** Two different claims
should not be conflated. *Demonstrated:* the tool is domain-agnostic in operation —
labels are user-defined per project, the annotator accepts any uploaded image, and
the open-vocabulary tier proposes boxes for typed labels on classes it was never
trained on. The exported dataset is the fine-tuned tier at work: ~2,000 NEU-DET
images AI-annotated by our own detector and exported to COCO, which shows the
assisted-annotation workflow producing a dataset at scale. *Quantified on one domain
only:* the detector metrics (§5) are measured on NEU-DET; a 0.777 mAP there does not
prove equal performance on medical, natural or other images. The platform is built
to generalise and functions across domains, but the strong quantitative evaluation
is domain-specific — a multi-domain fine-tuning benchmark, and a larger cross-domain
export, are future work.

## 2. Features and why each one helps

![The Markr annotator: user-defined, colour-coded labels; confirmed boxes (mug, book, ball) alongside a dashed AI proposal ("pen ?82%") awaiting one-click review; the proposal filter and accept/reject tools; and the live AI scorecard and dataset-health read-outs in the right panel.](figures/02_annotator.png)


| Feature | What it does | Why it helps the user |
|---|---|---|
| Projects + user-defined labels | Each project owns its own label set; labels created/edited/deleted in the UI | Not tied to any dataset; labels are never hard-coded |
| Manual box + polygon tools | Draw, edit, delete, undo on a canvas | The baseline; always available, fully offline |
| Open-vocabulary pre-annotation | Your own labels → boxes, zero-shot, on unseen domains (GroundingDINO); quality varies with domain/prompt | AI assistance that generalises to new domains and new classes, no training |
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

![Markr's two-service architecture: a vanilla-JS browser client talks only to the FastAPI API service, which owns SQLite and the image files and calls a separate FastAPI + PyTorch model service for GroundingDINO, SAM and the Faster R-CNN detector registry.](figures/04_architecture.png)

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

**Evaluation protocol.**

| Item | Value |
|---|---|
| Training set | 1,440 NEU-DET images |
| Held-out set | 360 images, never in training |
| Model selection | best epoch by held-out mAP@0.5 (same held-out set — see caveat) |
| Final metric | COCO mAP@0.5 and mAP@0.5:0.95 (pycocotools), on the held-out set |
| Same split + metric across models | yes — Faster R-CNN, RetinaNet, improve-loop and active-learning runs all use it |
| Seeds | single seed per run (seed 40 for the sampling runs) |
| Reproducibility record | commit, device, library versions, seed and image count in `eval/results/**/run_info.json` |

**Caveat on model selection and seeds (read these results as indicative).** The
held-out split is used both to pick the best epoch and to report the final number,
so there is no separate validation set and the headline mAP is a mild upper bound.
The per-epoch curve is flat near the top (0.772–0.777 across epochs 6–12, §5.2–5.3),
so the effect is small, but a clean train/validation/test split is the correct fix
(§6). Runs are single-seed, so the Faster R-CNN vs RetinaNet gap (§5.4) and the
data-scaling dips (§5.2) are indicative, not statistically tested; repeated seeds
with mean ± sd are future work.

### 5.1 Detector quality — fine-tuning (headline)

| Round | Model | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|---|
| 0 | COCO backbone + fresh (untrained) defect head | **0.000** | 0.000 |
| 1 | fine-tuned (best, epoch 9) | **0.777** | 0.415 |

**On the 0.000 baseline.** To be precise, round 0 is *not* the untouched COCO
detector evaluated on defects. Fine-tuning replaces Faster R-CNN's COCO
classification head with a newly-initialised 6-class defect head
(`scripts/det_common.py`), and round 0 measures that model *before* any training —
so its head is random and it scores a true 0.000. This is the correct "before" for
the improve-loop: the same architecture, pre- vs post-fine-tuning. (The original
COCO detector also cannot find defects, since they are not COCO classes, but that
is a separate point.) Fine-tuning the fresh head lifts it to a strong detector. Training converges smoothly (holdout mAP@0.5 by epoch: 0.741 @3,
0.772 @6, 0.777 @9, 0.772 @12); the best checkpoint (epoch 9) is saved and served.
**On the three sets of numbers in §5.** The report cites mAP from three distinct
runs, which is why the second decimals differ slightly; they are not the same
evaluation reported inconsistently:

| Source | mAP@0.5 | mAP@0.5:0.95 | What it is |
|---|---|---|---|
| §5.1 headline | 0.777 | 0.415 | the saved best checkpoint (epoch 9), the figure to quote |
| §5.1 per-class re-eval | 0.778 | 0.418 | the same checkpoint re-scored by `per_class_ap.py` (slightly different pycocotools accumulation) |
| §5.4 architecture run | 0.775 | 0.420 | a *separate* training run for the Faster-R-CNN-vs-RetinaNet comparison (12 epochs, its own seed) |

The **headline is 0.777 / 0.415** (§5.1). The ±0.001–0.003 spread is the expected
difference between independent runs and evaluation passes, not a discrepancy to
resolve; the §5.4 row is a different model-selection run and is labelled as such.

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

Detection quality rises steeply with the first few hundred human-labeled images, a
small-scale analogue of the SAM data engine: each batch the human corrects makes
the model better. The 160→200 decrease is a non-monotonic result in this single
run; its cause may relate to sample composition or optimisation variability and
would need repeated-seed experiments to investigate (§5 protocol caveat).

### 5.3 Active learning — uncertainty vs random (a negative result)

`scripts/active_learning.py` compares labeling the most-uncertain images first
(1 − mean top-k box score) against random, retraining and re-measuring on the
fixed holdout each round (seed 40, +40/round, 8 epochs):

| Labeled images | 40 | 80 | 120 | 160 | 200 |
|---|---|---|---|---|---|
| random | 0.104 | 0.278 | 0.364 | **0.510** | 0.457 |
| uncertainty | 0.094 | 0.185 | 0.269 | 0.280 | 0.331 |

**Uncertainty sampling did not beat random — it was consistently worse** (at 160
images, 0.280 vs 0.510). This is **exploratory and single-seed**: it shows the
effect clearly on this run, but it is one seed, so the two explanations below are
*hypotheses*, not established causes. Candidate causes, consistent with the
active-learning literature: (1) early in training the model's confidence is
unreliable, so "most uncertain" is noise; (2) uncertainty sampling over-selects
hard, ambiguous or redundant defect crops and can skew class balance, whereas
random sampling keeps the batch representative — a known failure mode of naive
pool-based uncertainty sampling. Confirming which (and the 160→200 dip in the
random arm) needs repeated seeds with mean ± sd and a class-distribution comparison
of the selected batches — future work. The practical takeaway still holds and is
how Markr uses it: order the review queue by uncertainty to surface likely model
errors for the human to check, but **seed training sets by random/stratified
sampling**, not pure uncertainty.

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
This probes one setup — simulated point clicks against one challenging domain — so
it is exploratory, and three honesty caveats bound it. (1) **Protocol vs workflow:**
these numbers measure point-prompted SAM on defects; Markr's actual mask workflow is
**box-prompted** SAM ("Masks from boxes"), which the protocol here does not score.
Evaluating point / multi-point / box prompts separately against the same GT is the
right next step and would show which setup matters for the tool. (2) the GT groups
all same-class regions in an image into one instance, so a single click cannot cover
disjoint regions — a per-connected-component eval would raise the absolute numbers
but not the conclusion; (3) the GT masks are polygon-approximated.

**Takeaway.** SAM is the right tool for the general-purpose / natural-image assist
(its design), but industrial defect segmentation needs a domain-specific model —
the same lesson as the detector (COCO→fine-tune). It also argues for **box-prompted
SAM** (Markr's "Masks from boxes") over bare point clicks, and for a trained
segmentation head as future work. This stands as a useful limit of the pretrained
segmentation tier, honestly measured rather than assumed.

### 5.6 Effort saved — manual vs assisted (pilot study)

Does AI assistance reduce annotation effort? We measure this inside the tool from
the provenance log (`eval/effort_report.py`). **This is a small single-annotator
pilot, and its design is between-images, not paired:** Markr's study mode assigns
each image a *single* condition — manual or AI-assisted — counterbalanced across
images, so the manual and the assisted boxes come from *different* images, not the
same image labelled twice. Read the numbers as indicative of where the effort goes,
not as a validated general speed-up.

**Protocol.** Every event (create / accept / reject) is logged with its mode. In
the manual condition the AI is hidden and every box is drawn by hand. In the
assisted condition the detector's proposals appear when the image opens, *before*
the human acts; the annotator accepts, rejects, or draws boxes the detector missed.
Accepted proposals are checked against the dataset's ground-truth boxes.

**Results (counts, split by mode).**

| condition | boxes | how they were made |
|---|---|---|
| manual | 8 | all drawn by hand |
| assisted | 107 | 105 AI proposals accepted (one click each) + 2 AI misses drawn by hand; 0 rejected |

The claim the data supports is the **AI's share of the work in the assisted
condition: 105 of 107 boxes (98%) came from the detector, each confirmed with a
single click.** As an *illustrative* per-box cost, a hand-drawn box is a two-corner
drag (~2 clicks) while an accepted proposal is ~1 click, so per confirmed box the
assisted condition used roughly half the interactions — but this compares different
images and is not a paired measurement. The high accept rate reflects an accurate
detector (0.78 mAP) on held-out images from its own domain; it is not evidence of
precision in general, and on a harder domain, or with the open-vocabulary tier, the
saving would be smaller. The in-app **AI scorecard** shows the provenance live.

**What this does and does not establish.** It establishes that, for an accurate
detector on in-domain images, the AI can produce the large majority of the boxes at
one click each. It does **not** establish a general time saving: one annotator, a
small between-image sample, interaction count as a proxy for effort rather than
wall-clock time, and no difficulty stratification. We deliberately report **no
single "N× faster" headline**, because the between-image design does not support
one. A larger, multi-annotator, difficulty-stratified, *paired* (same image in both
conditions) timed study is the clear next step (§6).

![The project Insights page: headline counts, labeling progress, class balance, object-size and labels-per-image distributions, how each label was made (hand vs AI-then-confirmed), and pre-export checks — all computed from label provenance, no model run.](figures/03_insights.png)


**Why count, not wall-clock.** Markr also logs per-image seconds, but on a single
short session the median is distorted by model warm-up, so we do not report a time
figure — interaction count is the reproducible measure at this scale. Literature
anchors for context: interactive tools cut per-object effort ~2–3× (e.g. SAM
~34 s → ~14 s per mask).

### 5.7 Failure cases

- The COCO detector mislabels out-of-distribution images (observed: an airplane
  labeled "backpack"). Motivates fine-tuning and a confidence threshold.
- The fine-tuned detector's hardest cases are low-contrast *crazing* and the
  visually similar *inclusion* vs *patches* classes, where the per-class AP is
  lowest (§5.1); thin *scratches* are also where zero-shot SAM masks bleed into the
  background, which is why masks on this domain use box prompts rather than a bare
  click (§5.5).

## 6. Limitations

- **Generalisation across domains is not quantitatively tested.** The platform is
  domain-agnostic by design and functions on any uploaded image with user-defined
  labels, but the only quantitative detector evaluation is on NEU-DET. Performance
  of the open-vocabulary and fine-tuned tiers on other domains (medical, natural,
  documents, aerial) is not measured here; a multi-domain benchmark is future work.
- Detection mAP is reported on a held-out split of NEU-DET; generalization to
  other steel/defect sources is not yet tested (an out-of-distribution set is
  future work).
- The effort study uses a single annotator and a small between-image,
  counterbalanced design. It is domain-faithful but does not establish a general
  speed-up or support a paired comparison.
- SAM runs at ViT-B for speed; a larger SAM would give better masks at higher
  cost. More fundamentally, zero-shot SAM segments steel defects poorly (§5.5) —
  masks on this domain need box prompts or a trained segmentation head.
- The tool is image-only (per the brief) and single-user by design.

## 6.1 Licensing and reusability

The **Markr source code** is released under the **MIT licence** (`LICENSE` in the
repo), and the models it runs are permissive — GroundingDINO and SAM are
Apache-2.0, the torchvision detectors (Faster R-CNN, RetinaNet) BSD-3-Clause — so
no *code* component carries a copyleft (GPL/AGPL) obligation. This is a deliberate
choice: the application itself can be used, modified and shipped, including
commercially, without the surrounding codebase having to be released under the same
terms. (Permissively licensed detectors were chosen over the popular but
AGPL-licensed YOLO family for exactly this reason.)

Two scoping caveats, to avoid over-claiming. (1) **The exported dataset and the
fine-tuned weights are not covered by Markr's MIT licence** — they are derived from
the NEU-DET images, so their reuse follows **NEU-DET's own terms**, which a
downstream user must check independently; MIT governs the tool, not third-party
data. (2) The commercial-use statement concerns licences only, not fitness for any
particular use.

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

**Our artifacts** (full URLs, one per line):

- Source code: <https://github.com/simranamesar/markr-annotate>
- Fine-tuned detector: <https://huggingface.co/samesar/markr-neu-det-detector>
- Annotated dataset: <https://huggingface.co/datasets/samesar/markr-annotated-dataset>

No existing annotation tool was forked, wrapped or configured; all models are
downloaded and run in our own code; no hosted model API is used.
