# Markr — demo video script (~2.5 min)

Record with QuickTime (⌘⇧5 → Record Screen). Have **both services running** (model
dot green) and a browser at `localhost:8000`, hard-refreshed. Each scene lists the
**action** (what to click) and **narration** (what to say — read it or paraphrase).
Keep the mouse deliberate; pause ~1 s after each click so the viewer can follow.

> **Most important for the grade:** Scenes 2–3 are the general-purpose proof the
> examiner is looking for — a *new* project, a *non-defect* domain, *self-defined*
> labels, and GroundingDINO annotating them **without any code change**. Do these on
> camera, unbroken, and say the "no code change" line in Scene 3. Scene 5 then shows
> your trained model on the defect domain. Together they prove both tiers.

---

### Scene 1 — What it is (0:00–0:15)
**Action:** Start on the landing page.
**Narration:**
> "This is Markr, a local, AI-assisted image-annotation platform I built for the
> AI Vision project. It's general-purpose — you can annotate any kind of image,
> you define your own labels, and the AI assistance helps even on images it was
> never trained on. Everything runs locally; it doesn't call any hosted AI service."

### Scene 2 — Your own project and labels (0:15–0:35)
**Action:** Start a project → **Blank** → name it "Demo". In the Labels panel, add
`person`, `cat`, `cup`, `coins`. Show the colour picker on one label.
**Narration:**
> "Projects start empty — no labels are hard-coded. I define my own label set here,
> each with its own colour. A different project could be medical scans or street
> scenes with a completely different vocabulary."

### Scene 3 — Open-vocabulary pre-annotation (0:35–1:10)  ← the key moment
**Action:** Upload ~4 of the sample images (astronaut, cat, coffee cup, coins).
Open one. Set the model dropdown to **open-vocab (your labels)**. Click
**Pre-annotate**. Boxes appear.
**Narration:**
> "Now the AI assistance. This is an open-vocabulary detector — GroundingDINO,
> running locally. I give it my own label names as text, and it proposes boxes for
> those classes, zero-shot, on images nothing was trained on. One click and it's
> pre-annotated. This is what lets the assistance generalise to new domains and new
> labels."

> **Say this explicitly (it's the general-purpose proof):** "Note what just happened —
> a brand-new project, a domain that isn't steel defects, labels I typed myself that
> appear nowhere in the source code, and the AI annotated them. I did not change a
> single line of code to make this work."

### Scene 4 — Correct, and masks (1:10–1:40)
**Action:** Delete or drag-fix one wrong box; draw one missing box by hand (press
`b`). Then click **Masks from boxes** (or the **AI mask** tool → click an object).
A SAM mask appears.
**Narration:**
> "I stay in control — I accept the good boxes, fix the rest, and draw anything it
> missed. For masks, this uses SAM, the Segment Anything Model, also pretrained and
> local: it turns each box, or a single click, into a pixel mask — far faster than
> drawing polygons by hand."

### Scene 5 — My fine-tuned model (1:40–2:05)  ← the training contribution
**Action:** Switch to the **Steel defects** project (or use the Metrics page — see
note). Select the **neu_det** model. Pre-annotate a defect image → defect boxes.
**Narration:**
> "The open-vocab and SAM models are pretrained. But I also trained my own: a Faster
> R-CNN detector I fine-tuned on a steel surface-defect dataset. The COCO model
> scored zero on defects; after fine-tuning inside the tool it reaches 0.78 mAP.
> Here it is finding real defects."
**If you don't have defect images locally:** instead open the **Metrics** page and
show the training curve / per-class AP / model-comparison charts, and say the same
narration over them.

### Scene 6 — Export + effort (2:05–2:30)
**Action:** Right panel → **Export → COCO JSON** (file downloads). Then open the
**Projects** dashboard or **Metrics** page briefly.
**Narration:**
> "Annotations export to standard COCO and YOLO, so the dataset drops straight into
> any training pipeline. And because every action is timed, the tool measures how
> much the AI actually saves — assisted annotation was [X]× faster than manual in my
> study."  *(fill in your effort-study number, or cut this clause)*

### Scene 7 — Close (2:30–2:45)
**Action:** Back on the landing page or dashboard.
**Narration:**
> "To sum up: a general-purpose annotation tool with assistance that generalises,
> plus a detector I fine-tuned myself. Every model is downloaded and run in my own
> code — no existing annotation framework was reused, and no hosted AI API is
> called. Thanks for watching."

---

**Tips**
- Total ~2.5 min; if you're over, trim Scene 4 or 6.
- Do a silent dry-run first so the clicks are smooth, then record.
- Speak a touch slower than feels natural.
- If a model call is slow (first SAM/GroundingDINO download), pause recording and
  resume once it's warm — don't film the download wait.
