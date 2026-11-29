# Markr — submission checklist

Deadline: Sun 30 Nov 2026, 23:59 (Moodle). Maps the brief's four deliverables to
status and the exact remaining steps.

## 1. Report ✅ draft ready → fill two numbers
`docs/report.md`. Complete except:
- §5.6 Effort saved — paste the table from `eval/effort_report.py` (see below).
- §5.5 SAM mask quality — optional; run `eval/sam_noc.py` if you add mask GT.
- §5.7 — add 1–2 real failure screenshots once you annotate.
Export to PDF for Moodle when the numbers are in.

## 2. Source code ✅ done
- Git repo with README, one-command run (`make dev` / `docker compose up`),
  and `eval/` scripts to reproduce every number.
- **Push it:** `git add -A && git commit -m "final" && git push`, then put the
  repo link in the report.

## 3. Demo video ⟨record, ~2 min⟩
Screen-record (QuickTime: Cmd-Shift-5) this exact flow. Have the model dot green.

1. **Landing** → Start a project → Blank → name it. (Shows general-purpose: you
   define your own labels, not a fixed dataset.)
2. **Add 2–3 labels** in the Labels panel; show the colour picker.
3. **Upload** a few images.
4. **Open-vocab pre-annotate** — pick "open-vocab (your labels)", click
   Pre-annotate; boxes appear for *your* labels on images nothing was trained on.
   (This is the "assistance that generalises" point — say it out loud.)
5. **Correct** one: fix/delete a wrong box, draw a missing one.
6. **AI mask** — pick the AI-mask tool, click an object, SAM returns a mask; Enter.
7. (Optional) switch to the **defect project**, pick the `neu_det` model, show the
   fine-tuned detector finding real defects — the case-study payoff.
8. **Export** → COCO → file downloads. End on the Projects dashboard.

## 4. Exported dataset ⟨produce⟩
The brief wants one dataset annotated *with the tool*, standard format, + images.
- Annotate a real batch (the effort-study batch doubles as this).
- In the annotator: Export → **COCO JSON** (and YOLO if you like).
- Zip the COCO JSON together with the image files from `data/images/`.
- Upload the zip (or a link) per the brief.

## Effort study (feeds §5.6) — the one graded metric still open
Full protocol in `docs/effort-study.md`. Short version:
1. One project, one target class, upload 12–20 images, model dot green.
2. Right panel → Study mode → set class, assignment "Alternate", your initials →
   Build plan.
3. Annotate every image in the shown mode (manual = draw; assisted =
   pre-annotate then correct), press Next each time, finish the plan.
4. `python eval/effort_report.py --db data/annotate.db --csv eval/effort.csv`
5. Paste the table into report §5.6; keep `eval/effort.csv`.

## Suggested order for the weekend
1. Effort study (30 min) → gives §5.6 numbers.
2. Record the demo video (the study batch is already annotated — reuse it).
3. Export that batch as the dataset deliverable.
4. Fill report numbers, export PDF.
5. `git push`, collect the four Moodle links.
