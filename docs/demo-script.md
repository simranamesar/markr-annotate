# Markr — demo video script (record-ready, ~3 min)

A shot-by-shot script. **PRESS** = exactly what to click/type. **SAY** = read it or
paraphrase. Keep the mouse slow and pause ~1 s after each click so the viewer can
follow. Aim for one clean take; you can trim later.

## Before you hit record (setup)
1. **Both services running.** In two terminals (or `docker compose up`):
   - model service on `:9000` — the AI-status dot in the top bar must be **green**.
   - api service on `:8000`.
   - If `neu_det` isn't in the model dropdown: `python scripts/fetch_weights.py` then restart the model service.
2. Browser at **`http://localhost:8000`**, hard-refreshed (Cmd+Shift+R).
3. Have ready: **4–6 everyday images** (not steel defects) in a folder — e.g. a cat,
   a coffee cup, a bicycle, a street scene. (Any non-NEU-DET images prove the point.)
4. Close other tabs; full-screen the browser; QuickTime → ⌘⇧5 → Record Selected Portion.

---

## Scene 1 — What it is (0:00–0:15)
**PRESS:** Start on the landing page (`localhost:8000`). Let the hero animation play once.
**SAY:**
> "This is Markr — a general-purpose, AI-assisted image annotation tool I built from
> scratch. You define your own labels, the AI proposes boxes and masks, and you stay
> in control. Everything runs locally. Let me show you it working on a brand-new
> domain first."

## Scene 2 — A new project, your own labels (0:15–0:35)  ← general-purpose proof (1/2)
**PRESS:** Click **Open the annotator** (or **Projects → New project**). Choose **Blank**.
Name it `Everyday demo`. In the **Labels** panel, type and **Add**: `cat`, `cup`,
`bicycle`. Click a label's colour swatch to show the colour picker.
**SAY:**
> "I start a completely empty project and type my own labels — cat, cup, bicycle.
> Nothing is hard-coded; these labels exist only in this project. A different project
> could be medical scans or documents with a totally different vocabulary."

## Scene 3 — Open-vocabulary AI on a new domain (0:35–1:15)  ← the key scene (2/2)
**PRESS:** **Upload** your 4–6 everyday images (drag them onto the drop zone). Open one.
In the toolbar set the model dropdown to **open-vocab (your labels)**. Click
**Pre-annotate**. Dashed proposal boxes appear.
**SAY:**
> "Now the AI. This is GroundingDINO, an open-vocabulary detector running locally. I
> hand it my own label names as text, and it proposes boxes for those classes —
> zero-shot, on images nothing was trained on. One click and it's pre-annotated."

**PRESS:** Pause on the result for a beat.
**SAY (say this clearly — it's the proof):**
> "Note what just happened: a brand-new project, a domain that isn't steel defects,
> labels I typed myself that appear nowhere in the source code — and the AI annotated
> them. I did not change a single line of code to make this work."

*(Optional, if you set search words: click the ⌕ next to a label, type e.g.
`espresso cup`, and say "I can also give a label more specific search words without
renaming it.")*

## Scene 4 — Review and correct (1:15–1:40)
**PRESS:** Accept the good proposals (click the ✓, or **Accept all**). Reject a wrong
one (✕). Press **`b`** and drag one box the AI missed. Switch a box's class with a
number key (`1`/`2`/`3`).
**SAY:**
> "I review the proposals — accept the good ones, reject the wrong ones, and draw
> anything it missed. Every box is tagged by where it came from — manual or AI — so
> the tool can measure the AI's contribution later."

## Scene 5 — Masks with SAM (1:40–2:00)
**PRESS:** Select the **AI mask** tool (or click **Masks from boxes**). Click an object;
a SAM mask appears. Press **Enter** to keep it.
**SAY:**
> "For pixel masks it uses SAM — the Segment Anything Model, also pretrained and
> local. One click, or an existing box, becomes a precise mask — far faster than
> clicking polygon corners by hand."

## Scene 6 — My fine-tuned model (2:00–2:25)  ← the training contribution
**PRESS:** Switch to the **Steel defects** project in the project switcher. Open a defect
image. Set the model dropdown to **neu_det** (your fine-tuned detector). Click
**Pre-annotate** → defect boxes appear.
**SAY:**
> "The open-vocab and SAM models are pretrained. But I also trained my own: a Faster
> R-CNN detector I fine-tuned on a steel surface-defect dataset, inside this tool. A
> COCO model scores zero on these defects; after fine-tuning it reaches 0.78 mAP.
> Here it is finding real defects — and I used it to AI-annotate a 2,000-image
> dataset."
*(If no defect images are handy: open the **Metrics** page and show the training curve
/ per-class AP / model-comparison charts over the same narration.)*

## Scene 7 — Insights + measurement (2:25–2:45)
**PRESS:** Click **Insights** in the top bar. Let the dashboard load (counts, progress,
class balance, label source, pre-export checks).
**SAY:**
> "Because every label is logged with its provenance, the Insights page shows what's
> in the dataset and how it was made — the AI's share, class balance, and checks
> before export. I measure the AI's contribution rather than just claiming it."

## Scene 8 — Export + close (2:45–3:00)
**PRESS:** Go to the **Export** panel. Click **COCO JSON**, then show the other buttons
(YOLO, Pascal VOC, PNG masks, CSV, images-with-labels). A file downloads.
**SAY:**
> "Finally, export — COCO, YOLO, Pascal VOC, PNG masks, a CSV, or images with the
> labels drawn on. The annotated dataset is a standard-format deliverable. That's
> Markr: your labels, AI assistance that generalises, your own trained model when you
> need it, and a measured result at the end. Thanks for watching."

---

## Notes
- **Total ~3 min.** If you're over, trim Scene 5 (masks) or shorten Scene 8.
- Scenes **2–3** are the most important for the grade — do them unbroken and say the
  "no code changed" line. Scene **6** is your training contribution. Together they
  prove both the general-purpose platform and the applied-ML work.
- Don't claim a time speed-up on camera — the effort study is a small pilot. If you
  mention it, say "the AI produced most of the boxes at one click each" and leave it there.
- If the model dot is grey, the model service isn't up — fix that before recording;
  the manual tools work without it, but the AI scenes won't.
