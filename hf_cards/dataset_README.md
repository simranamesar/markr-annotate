---
license: other
license_name: neu-det-derived
task_categories:
- object-detection
tags:
- image-annotation
- coco
- surface-defect
- steel
pretty_name: Markr annotated NEU-DET dataset
---

# Markr — annotated NEU-DET dataset

An object-detection dataset annotated with **Markr**
([source code](https://github.com/simranamesar/markr-annotate)), an AI-assisted
image annotation platform, exported in standard **COCO** format. It is the worked
"exported dataset" deliverable for the AI Vision project and shows the
assisted-annotation workflow producing a dataset at scale.

## Contents
`markr-dataset.zip`
- `annotations_coco.json` — COCO detection annotations (bbox `[x, y, w, h]` in pixels)
- `images/` — the source images (`file_name` in the JSON matches)

## Stats
**2,037 images · 9,743 bounding boxes · 6 classes**
(`crazing`, `inclusion`, `patches`, `pitted_surface`, `rolled-in_scale`, `scratches`).

Validates cleanly with pycocotools.

### Composition (read before using as a benchmark)
These are the complete downloaded **NEU-DET** mirror processed by Markr. The
**canonical NEU-DET benchmark is 1,800 images** (6 classes × 300; 1,440 train /
360 held-out), and that canonical split is what the project's quantitative
evaluation uses. The extra ~237 files in this export are additional mirror files
that were **not deduplicated or independently verified**, so treat this link as a
workflow artifact, not a curated 2,037-image benchmark.

## How it was made
NEU-DET images were processed in Markr and **pre-annotated by the project's
fine-tuned Faster R-CNN detector** (the model trained in this project). The boxes
are therefore **AI-generated proposals** exported to COCO — they demonstrate the
assisted-annotation pipeline at scale, and are model predictions rather than a
re-verified human gold standard.

## Licensing
The images derive from the **NEU-DET** dataset, so their reuse follows
**NEU-DET's own terms**, which a downstream user must check independently. Markr's
MIT licence covers the tool, not this data.

## Load
```python
from pycocotools.coco import COCO
coco = COCO("annotations_coco.json")
print(len(coco.getImgIds()), "images,", len(coco.getAnnIds()), "annotations")
```
