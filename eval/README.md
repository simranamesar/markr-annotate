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
