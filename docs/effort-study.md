# Effort study — manual vs AI-assisted annotation

This is the "effort saved" half of the evaluation (the brief asks to measure
both model quality **and** effort saved). Markr logs every image's time and
clicks per mode, and `eval/effort_report.py` turns the log into a table.

## What is measured

For each image the annotator records an `image_done` event with elapsed seconds,
click count, and mode (`manual` or `assisted`). The tool builds a
**counterbalanced** plan so order effects cancel: images alternate manual /
assisted (flipped per participant), or first-half-manual if you prefer blocks.

## Protocol (~30 min)

1. **Pick a project and upload a batch.** Use a single project with one clear
   target class. 12–20 images is enough; more tightens the numbers. The defect
   project (NEU-DET) is a good choice because the fine-tuned model gives real
   assistance.
2. **Start both services** (`make dev` or `make dev-model` + `make dev-api`) so
   the model dot is green — the assisted condition needs it.
3. **Open the annotator**, scroll to **Study mode** in the right panel.
   - Set the **target class**.
   - Assignment: **Alternate manual / assisted** (recommended).
   - Participant id: your initials.
   - Click **Build plan**.
4. **Annotate every image the study shows you**, in order. The banner tells you
   the mode for the current image:
   - **Manual** images: draw every box by hand (press `b`, drag). No pre-annotate.
   - **Assisted** images: click **Pre-annotate** (or press `a`) first, then only
     correct what's wrong — accept good boxes, fix or delete bad ones, add any
     the model missed.
   - Press **Next** after each image (this is what logs the timing). Annotate at
     a natural, honest pace — don't rush one mode.
5. **Finish the plan.** When it says "Study complete", the log is written.

## Generate the report

```bash
python eval/effort_report.py --db data/annotate.db --csv eval/effort.csv
```

Output is a Markdown table (seconds/image and clicks/image, manual vs assisted,
with a speed-up ratio), proposal accept rate, AI-mask count, and — if SciPy is
installed — a Mann-Whitney significance test. Paste the table into the report's
evaluation section and keep `eval/effort.csv` as the raw data.

## Reading the result honestly

- The speed-up is the headline (e.g. "assisted was ~2–3x faster per image").
- Report clicks/image too — it's a cleaner effort proxy than wall-clock on a
  small sample.
- With only a dozen images per mode the significance test is indicative, not
  conclusive; say so. A paired Wilcoxon on matched images is the stronger test
  if you annotate the same images in both modes on different days.
- If assisted is *not* faster for some class, that's a legitimate finding worth
  reporting (e.g. tiny/ambiguous defects where correction costs as much as
  drawing).
