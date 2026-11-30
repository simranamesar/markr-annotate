# Evaluation

Reproduces the two halves of the report's evidence. Run the model service first
(`make gpu` on datalab, or `make dev-model`), with a hold-out dataset loaded.

## 1. Model quality (no humans)

**Detector mAP** on a held-out COCO set:
```bash
python eval/evaluate_detector.py \
  --gt data/neu_det_coco/annotations.json \
  --images data/neu_det_coco/images \
  --model-url http://localhost:9000 --conf 0.05
```
Reports mAP@0.5, mAP@0.5:0.95 and per-class AP (via pycocotools).

**SAM click-to-mask NoC / mIoU** (simulated clicks, RITM protocol) on a set with
ground-truth masks (e.g. Severstal converted to COCO):
```bash
python eval/sam_noc.py --gt masks_coco.json --images imgs/ \
  --model-url http://localhost:9000 --max-clicks 20
```
Reports mIoU after 1/3/5 clicks and NoC@0.85 / NoC@0.90.

## 1b. Training & research experiments (on the GPU box)

```bash
# fine-tune + round-0 vs round-1 mAP, per-epoch eval, best checkpoint saved
python scripts/train_detector.py --coco data/neu_det_coco/annotations.json \
    --images data/neu_det_coco/images --epochs 12 --eval-every 3 --out weights/neu_det.pth

# improve-loop: mAP vs amount of labeled data
python scripts/improve_loop.py --coco ... --images ... --fractions 0.1,0.25,0.5,1.0 --epochs 12

# active learning: uncertainty vs random sampling (writes eval/results/active_learning.csv/.png)
python scripts/active_learning.py --coco ... --images ... --seed-size 20 --batch 20 --rounds 4 --epochs 8

# architecture comparison: Faster R-CNN vs RetinaNet (writes eval/results/model_comparison.csv)
python scripts/compare_models.py --coco ... --images ... --archs faster_rcnn,retinanet --epochs 12

# SAM variant comparison: run sam_noc.py twice with different SAM checkpoints
MARKR_SAM_MODEL=facebook/sam-vit-base python eval/sam_noc.py --gt masks_coco.json --images imgs/
```
View any of the result files (`*.csv`, `weights/*.metrics.json`) in the app's
**Metrics** page (top bar of the annotator): drop the files in and it charts them.

## 2. Effort saved (manual vs assisted)

After annotating (ideally via **study mode**), summarise the logged events:
```bash
python eval/effort_report.py --db data/annotate.db --csv effort.csv
```
Reports median/IQR seconds and clicks per image per mode, the speed-up ratio,
proposal accept rate, and a significance test (install `scipy`).

## Caveats to state in the report
- A COCO-pretrained detector has seen COCO classes, so COCO numbers are not "unseen".
- Compare time only at matched quality (also report final IoU vs ground truth).
- The timed study starts at n=1; report it as a domain-faithful choice and scale to ~3.
