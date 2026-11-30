// Markr annotation tool. Vanilla JS + canvas; all drawing/editing/effort logic
// is ours. Manual tools (box, polygon) + AI assist (detector pre-annotation and
// SAM click-to-mask). Per-image effort (time, clicks, accept/edit/reject) is
// logged for the manual-vs-assisted study. If the model service is down, the
// assist controls disable and manual annotation keeps working.

const API = "";
// Which project this annotator session is scoped to (null => the default
// project). Everything the user sees — labels, images, exports — belongs to it.
const PROJECT = new URLSearchParams(location.search).get("project");
function pq(sep) { return PROJECT ? `${sep}project_id=${PROJECT}` : ""; }

const canvas = document.getElementById("canvas");
const ctx = canvas.getContext("2d");

let classes = [], classColors = {}, currentClassId = null;
let tool = "box";
let image = null, imgEl = new Image();
let annotations = [], draft = null, selectedId = null, drawTo = null;
let modelOK = false;
let embedState = { imageId: null, pending: false };   // SAM embedding per image
let smart = null;                                       // active click-to-mask session
let effort = { open: null, clicks: 0, mode: "manual" };
let currentModel = "coco";                              // active detector (model selector)
let imageOrder = [];                                    // image ids in filmstrip order
let queueOrder = null;                                  // active-learning ordering, if applied
let flashId = null, flashUntil = 0;                     // transient highlight on list click

const palette = ["#2563eb","#dc2626","#16a34a","#d97706","#7c3aed","#0891b2",
  "#db2777","#65a30d","#ea580c","#4f46e5","#0d9488","#be123c"];

async function init() {
  await loadProject();                // topbar name + export links for this project
  await loadClasses();                // the project's user-defined label set
  loadScorecard();                    // AI-contribution readout
  loadHealth();                       // dataset-health check
  const hb = document.getElementById("h-refresh");
  if (hb) hb.onclick = loadHealth;
  const sel = document.getElementById("class-select");
  sel.onchange = () => { currentClassId = parseInt(sel.value); updateClassChip(); };

  document.getElementById("model-select").onchange =
    e => { currentModel = e.target.value; };

  // project switcher
  document.getElementById("project-select").onchange = e => {
    location.href = "app?project=" + encodeURIComponent(e.target.value);
  };
  document.getElementById("project-new").onclick = newProject;
  document.getElementById("project-rename").onclick = renameProject;

  // label management (add / remove / rename / recolour your own labels)
  document.getElementById("label-add").onclick = addLabel;
  document.getElementById("label-input").addEventListener("keydown", e => {
    if (e.key === "Enter") { e.preventDefault(); addLabel(); }
  });

  // annotation power tools
  document.getElementById("filter-proposed").onchange = renderAnnList;
  document.getElementById("accept-all").onclick = acceptAll;
  document.getElementById("reject-all").onclick = rejectAll;

  document.querySelectorAll(".tool").forEach(b => {
    b.onclick = () => selectTool(b.dataset.tool);
  });
  document.getElementById("undo").onclick = undoLast;
  document.getElementById("delete-sel").onclick = deleteSelected;
  document.getElementById("preannotate").onclick = preAnnotate;
  document.getElementById("preannotate-all").onclick = preAnnotateAll;
  document.getElementById("mask-boxes").onclick = maskBoxes;

  // keyboard-shortcuts help overlay
  document.getElementById("help-btn").onclick = () => toggleHelp(true);
  document.getElementById("help-close").onclick = () => toggleHelp(false);
  document.getElementById("help-overlay").addEventListener("click", e => {
    if (e.target.id === "help-overlay") toggleHelp(false);
  });
  document.getElementById("mode").onchange = e => { effort.mode = e.target.value; };
  document.getElementById("upload").onchange = handleUpload;
  document.getElementById("empty-upload").onclick = () => document.getElementById("upload").click();
  const confEl = document.getElementById("conf");
  confEl.oninput = () => { document.getElementById("conf-val").textContent = parseFloat(confEl.value).toFixed(2); };
  document.getElementById("queue-btn").onclick = reviewQueue;

  canvas.addEventListener("mousedown", onDown);
  canvas.addEventListener("mousemove", onMove);
  canvas.addEventListener("mouseup", onUp);
  canvas.addEventListener("dblclick", onDblClick);
  canvas.addEventListener("contextmenu", e => e.preventDefault());
  window.addEventListener("keydown", onKey);

  // study-mode controls
  document.getElementById("study-build").onclick = buildStudy;
  document.getElementById("study-next").onclick = studyNext;
  document.getElementById("study-stop").onclick = stopStudy;

  await checkModel();
  await loadModels();
  await loadImages();
  await loadStudy();
  setInterval(() => { if (image) redraw(); }, 1000);  // live timer
}

// ---------------- project + labels ----------------
let currentProject = null;

async function loadProject() {
  try {
    const projects = await (await fetch("api/projects")).json();
    const p = PROJECT ? projects.find(x => String(x.id) === String(PROJECT)) : projects[0];
    // Stale ?project= (deleted project) — drop back to the default project so
    // the URL and the data the user sees stay in sync.
    if (PROJECT && !p) { location.replace("app"); return; }
    currentProject = p || null;
    const sel = document.getElementById("project-select");
    if (sel) {
      sel.innerHTML = "";
      projects.forEach(x => {
        const o = document.createElement("option");
        o.value = x.id; o.textContent = x.name;
        if (p && x.id === p.id) o.selected = true;
        sel.appendChild(o);
      });
    }
    if (p) selectTool(p.task === "segment" ? "smart" : "box");
  } catch { /* fall back to a nameless default project */ }
  // make the export links carry this project
  const map = { "exp-coco": "api/export/coco", "exp-yolo-box": "api/export/yolo?segmentation=false",
                "exp-yolo-mask": "api/export/yolo?segmentation=true", "exp-voc": "api/export/voc",
                "exp-masks": "api/export/masks", "exp-csv": "api/export/csv",
                "exp-preview": "api/export/preview" };
  for (const [id, base] of Object.entries(map)) {
    const a = document.getElementById(id);
    if (a) a.href = base + (PROJECT ? (base.includes("?") ? "&" : "?") + `project_id=${PROJECT}` : "");
  }
  const insl = document.getElementById("insights-link");
  if (insl && PROJECT) insl.href = `insights?project=${PROJECT}`;
}

async function newProject() {
  const name = (prompt("Name the new project:", "") || "").trim();
  if (!name) return;
  const r = await fetch("api/projects", { method: "POST",
    headers: { "Content-Type": "application/json" }, body: JSON.stringify({ name }) });
  const p = await r.json();
  location.href = "app?project=" + encodeURIComponent(p.id);
}

async function renameProject() {
  if (!currentProject) return;
  const name = (prompt("Rename project:", currentProject.name) || "").trim();
  if (!name || name === currentProject.name) return;
  const pid = currentProject.id;
  const r = await fetch(`api/projects/${pid}`, { method: "PATCH",
    headers: { "Content-Type": "application/json" }, body: JSON.stringify({ name }) });
  if (!r.ok) { toast("Rename failed", "err"); return; }
  currentProject.name = name;
  const opt = [...document.getElementById("project-select").options].find(o => o.value == pid);
  if (opt) opt.textContent = name;
  toast("Project renamed", "ok");
}

async function loadScorecard() {
  try {
    const pid = PROJECT || (currentProject && currentProject.id);
    const s = await (await fetch(`api/projects/${pid}/scorecard`)).json();
    const pct = v => v == null ? "—" : Math.round(v * 100) + "%";
    document.getElementById("sc-aishare").textContent = pct(s.ai_share);
    document.getElementById("sc-accept").textContent = pct(s.accept_rate);
    const bs = s.by_source || {};
    document.getElementById("sc-detail").textContent =
      `${s.annotations} annotations · ${bs.manual || 0} manual, ${(bs.proposal||0)+(bs.edited||0)} from AI` +
      (s.proposals_reviewed ? ` · ${s.accepts}/${s.proposals_reviewed} proposals accepted` : "");
  } catch { /* scorecard unavailable */ }
}

async function loadHealth() {
  try {
    const pid = PROJECT || (currentProject && currentProject.id);
    const h = await (await fetch(`api/projects/${pid}/health`)).json();
    document.getElementById("h-labeled").textContent =
      `${h.labeled_images}/${h.images}`;
    document.getElementById("h-anns").textContent = h.annotations;
    const ul = document.getElementById("h-warnings");
    ul.innerHTML = "";
    if (h.ok) {
      const li = document.createElement("li");
      li.className = "ok"; li.textContent = "✓ No issues found — ready to export";
      ul.appendChild(li);
    } else {
      h.warnings.forEach(w => {
        const li = document.createElement("li");
        li.className = "warn"; li.textContent = w;
        ul.appendChild(li);
      });
    }
    document.getElementById("h-detail").textContent =
      h.imbalance_ratio ? `Class balance: ${h.imbalance_ratio}× most vs least common` :
      "Checks balance, unreviewed proposals and stray boxes before you export.";
  } catch { /* health unavailable */ }
}

async function loadClasses() {
  classes = await (await fetch(`api/classes${pq("?")}`)).json();
  classes.forEach((c, i) => { classColors[c.id] = c.color || palette[i % palette.length]; });
  renderClasses();
}

function updateClassChip() {
  const chip = document.getElementById("class-chip");
  if (chip) chip.style.background = currentClassId != null ? (classColors[currentClassId] || "#999") : "transparent";
}

// Refresh the per-label annotation counts without rebuilding the list (so an
// open colour picker isn't disturbed). Project-wide counts come from the server.
async function refreshLabelCounts() {
  try {
    const fresh = await (await fetch(`api/classes${pq("?")}`)).json();
    const by = new Map(fresh.map(c => [c.id, c.n_annotations || 0]));
    classes.forEach(c => { c.n_annotations = by.get(c.id) ?? c.n_annotations; });
    document.querySelectorAll("#label-list .label-count").forEach(el => {
      if (by.has(+el.dataset.cid)) el.textContent = by.get(+el.dataset.cid);
    });
  } catch { /* counts stay as-is */ }
  loadScorecard();   // AI-contribution stats change with the same annotation edits
}

function renderClasses() {
  // class picker on the toolbar
  const sel = document.getElementById("class-select");
  const keep = currentClassId;
  sel.innerHTML = "";
  classes.forEach(c => {
    const o = document.createElement("option");
    o.value = c.id; o.textContent = c.name; sel.appendChild(o);
  });
  currentClassId = classes.some(c => c.id === keep) ? keep
                   : (classes.length ? classes[0].id : null);
  if (currentClassId != null) sel.value = currentClassId;
  updateClassChip();

  // study target picker
  const scls = document.getElementById("study-class");
  if (scls) { scls.innerHTML = "";
    classes.forEach(c => { const o = document.createElement("option");
      o.value = c.id; o.textContent = c.name; scls.appendChild(o); }); }

  // editable label list: colour swatch (click to recolour), name (click to
  // rename), per-label annotation count, delete.
  const ul = document.getElementById("label-list");
  if (ul) {
    ul.innerHTML = "";
    if (!classes.length) {
      const li = document.createElement("li");
      li.className = "ann-empty"; li.textContent = "No labels yet — add your own above.";
      ul.appendChild(li);
    }
    classes.forEach((c, i) => {
      const li = document.createElement("li");
      const left = document.createElement("span"); left.className = "label-row";
      const color = document.createElement("input");
      color.type = "color"; color.value = classColors[c.id] || "#2563eb";
      color.className = "label-color"; color.title = "change colour";
      color.oninput = () => recolorLabel(c, color.value);
      const key = i < 9 ? `<span class="keyhint">${i + 1}</span>` : "";
      const name = document.createElement("span");
      name.className = "label-name"; name.title = "click to rename";
      name.innerHTML = `${c.name} ${key}`;
      name.onclick = () => renameLabel(c);
      const cnt = document.createElement("span");
      cnt.className = "label-count"; cnt.dataset.cid = c.id;
      cnt.textContent = c.n_annotations || 0;
      cnt.title = "annotations using this label";
      left.appendChild(color); left.appendChild(name);
      const words = document.createElement("button");
      words.textContent = "⌕"; words.className = "btn mini btn-ghost label-words";
      words.title = c.prompt
        ? `AI searches for: “${c.prompt}” (click to edit)`
        : "set AI search words for this label";
      if (c.prompt) words.classList.add("has-prompt");
      words.onclick = () => setLabelPrompt(c);
      const del = document.createElement("button");
      del.textContent = "✕"; del.title = "remove label"; del.className = "btn mini btn-ghost";
      del.onclick = () => removeLabel(c);
      const right = document.createElement("span"); right.className = "label-right";
      right.appendChild(cnt); right.appendChild(words); right.appendChild(del);
      li.appendChild(left); li.appendChild(right);
      ul.appendChild(li);
    });
  }
}

async function recolorLabel(c, color) {
  classColors[c.id] = color;           // optimistic: redraw immediately
  updateClassChip(); redraw(); renderAnnList();
  await fetch(`api/classes/${c.id}`, { method: "PATCH",
    headers: { "Content-Type": "application/json" }, body: JSON.stringify({ color }) });
}

async function setLabelPrompt(c) {
  // Optional words the open-vocab detector searches for, so a short label can
  // map to a more detectable phrase (label "tumor" → words "brain tumor").
  const cur = c.prompt || "";
  const val = window.prompt(
    `AI search words for “${c.name}”\n\n` +
    `What the open-vocab detector looks for. Leave blank to use the label name.\n` +
    `e.g. label “tumor” → “brain tumor”.`, cur);
  if (val === null) return;                 // cancelled
  const prompt = val.trim();
  if (prompt === cur) return;
  const r = await fetch(`api/classes/${c.id}`, { method: "PATCH",
    headers: { "Content-Type": "application/json" }, body: JSON.stringify({ prompt }) });
  if (!r.ok) { toast("Could not save search words", "err"); return; }
  c.prompt = prompt;
  await loadClasses();
  toast(prompt ? `“${c.name}” → AI searches “${prompt}”` : `Search words cleared`, "ok");
}

async function renameLabel(c) {
  const name = (prompt("Rename label:", c.name) || "").trim();
  if (!name || name === c.name) return;
  const r = await fetch(`api/classes/${c.id}`, { method: "PATCH",
    headers: { "Content-Type": "application/json" }, body: JSON.stringify({ name }) });
  if (!r.ok) { toast("Rename failed (name may already exist)", "err"); return; }
  await loadClasses();
  if (image) { annotations = await (await fetch(`api/images/${image.id}/annotations`)).json();
    redraw(); renderAnnList(); }
}

async function addLabel() {
  const inp = document.getElementById("label-input");
  const name = inp.value.trim();
  if (!name) return;
  const body = { name }; if (PROJECT) body.project_id = parseInt(PROJECT);
  const r = await fetch("api/classes", { method: "POST",
    headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  if (!r.ok) { toast("Could not add label (maybe a duplicate)", "err"); return; }
  inp.value = "";
  await loadClasses();
  toast(`Label “${name}” added`, "ok");
}

async function removeLabel(c) {
  if (c.n_annotations && !confirm(
      `Delete label “${c.name}”? ${c.n_annotations} annotation(s) use it and will be removed.`))
    return;
  await fetch(`api/classes/${c.id}`, { method: "DELETE" });
  await loadClasses();
  if (image) { annotations = await (await fetch(`api/images/${image.id}/annotations`)).json();
    redraw(); renderAnnList(); refreshCount(); refreshLabelCounts(); }
}

async function loadModels() {
  try {
    const data = await (await fetch("api/models")).json();
    const sel = document.getElementById("model-select");
    const dets = (data.detectors && data.detectors.length ? data.detectors : ["coco"]).slice();
    sel.innerHTML = "";
    // Open-vocabulary first: proposes boxes for THIS project's own labels on any
    // image, zero-shot. The clearest "generalises to new classes" option.
    if (data.open_vocab) {
      const o = document.createElement("option");
      o.value = "open_vocab"; o.textContent = "open-vocab (your labels)";
      sel.appendChild(o);
    }
    dets.forEach(n => {
      const o = document.createElement("option");
      o.value = n; o.textContent = n; sel.appendChild(o);
    });
    currentModel = data.open_vocab ? "open_vocab" : sel.value;
    sel.value = currentModel;
  } catch { /* keep default coco */ }
}

// ---------------- study mode ----------------
let study = null;   // {participant, total, done, items, cursor}

async function loadStudy(participant = "p1") {
  const plan = await (await fetch(`api/study/plan?participant=${participant}`)).json();
  if (plan.total > 0) { study = plan; study.cursor = plan.items.findIndex(i => !i.done);
    if (study.cursor < 0) study.cursor = plan.total - 1; enterStudy(); }
  renderStudy();
}
async function buildStudy() {
  const imgs = await (await fetch(`api/images${pq("?")}`)).json();
  if (!imgs.length) { toast("Upload images first.", "err"); return; }
  const body = { image_ids: imgs.map(i => i.id),
    class_id: parseInt(document.getElementById("study-class").value),
    assignment: document.getElementById("study-assignment").value,
    participant: document.getElementById("study-participant").value || "p1" };
  study = await (await fetch(`api/study/plan`, { method: "POST",
    headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) })).json();
  study.cursor = 0; enterStudy(); renderStudy(); gotoStudyImage();
}
function enterStudy() {
  document.getElementById("study-active").style.display = "";
  document.getElementById("study-setup").style.display = "none";
}
function stopStudy() {
  study = null;
  document.getElementById("mode").disabled = false;
  document.getElementById("study-active").style.display = "none";
  document.getElementById("study-setup").style.display = "";
}
async function studyNext() {
  if (!study) return;
  await flushEffort();
  await fetch(`api/study/item/${study.items[study.cursor].order_index}/done`,
    { method: "POST" });
  study.items[study.cursor].done = 1;
  if (study.cursor < study.total - 1) { study.cursor++; gotoStudyImage(); }
  else toast("Study complete \u2713 run eval/effort_report.py", "ok");
  renderStudy();
}
async function gotoStudyImage() {
  const item = study.items[study.cursor];
  const imgs = await (await fetch(`api/images${pq("?")}`)).json();
  const im = imgs.find(i => i.id === item.image_id);
  if (im) { await openImage(im); applyStudyItem(item); }
}
function applyStudyItem(item) {
  const modeSel = document.getElementById("mode");
  modeSel.value = item.mode; modeSel.disabled = true;
  effort.mode = item.mode;
  if (item.class_id) {
    currentClassId = item.class_id;
    document.getElementById("class-select").value = item.class_id;
  }
  renderStudy();
}
function renderStudy() {
  if (!study) return;
  const item = study.items[study.cursor];
  document.getElementById("study-progress").textContent =
    `Image ${study.cursor + 1} / ${study.total} · ${study.done} done`;
  document.getElementById("study-target").innerHTML =
    `Label: <b>${item.class_name || "any"}</b> · mode: <b>${item.mode}</b> (locked)`;
}

function selectTool(t) {
  tool = t; draft = null; smart = null;
  document.querySelectorAll(".tool").forEach(x =>
    x.classList.toggle("active", x.dataset.tool === t));
  redraw();
}

async function checkModel() {
  try {
    const h = await (await fetch(`api/model/health`)).json();
    modelOK = !!h.available;
    const note = document.getElementById("assist-note");
    const dot = document.getElementById("model-dot");
    note.textContent = modelOK
      ? `model ready · ${h.device || "?"}`
      : "model offline · manual only";
    if (dot) dot.classList.toggle("on", modelOK);
  } catch { modelOK = false; }
  document.getElementById("preannotate").disabled = !modelOK;
  const pa = document.getElementById("preannotate-all");
  if (pa) pa.disabled = !modelOK;
  const mb = document.getElementById("mask-boxes");
  if (mb) mb.disabled = !modelOK;
  const smartBtn = document.querySelector('[data-tool="smart"]');
  if (smartBtn) { smartBtn.disabled = !modelOK; smartBtn.title =
    modelOK ? "AI click-to-mask" : "model service offline"; }
}

// ---------------- images ----------------
async function handleUpload(e) {
  const files = [...e.target.files];
  let ok = 0, fail = 0;
  for (const file of files) {
    const fd = new FormData(); fd.append("file", file);
    try {
      const r = await fetch(`api/images${pq("?")}`, { method: "POST", body: fd });
      if (r.ok) ok++; else { fail++; console.error("upload failed:", await r.text()); }
    } catch (err) { fail++; console.error("upload error:", err); }
  }
  e.target.value = "";
  await loadImages();
  if (fail) toast(`${ok} uploaded, ${fail} failed — see console`, "err");
  else if (ok) toast(`${ok} image${ok > 1 ? "s" : ""} uploaded`, "ok");
}

async function loadImages() {
  let imgs = await (await fetch(`api/images${pq("?")}`)).json();
  if (queueOrder) {                        // active-learning ordering
    const rank = new Map(queueOrder.map((id, i) => [id, i]));
    imgs.sort((a, b) => (rank.get(a.id) ?? 1e9) - (rank.get(b.id) ?? 1e9));
  }
  imageOrder = imgs.map(im => im.id);
  const ul = document.getElementById("image-list");
  ul.innerHTML = "";
  imgs.forEach(im => {
    const li = document.createElement("li");
    li.className = "thumb-item"; li.dataset.id = im.id;
    const t = document.createElement("img");
    t.className = "thumb"; t.loading = "lazy"; t.alt = `image ${im.id}`;
    t.src = `api/images/${im.id}/file`;
    const meta = document.createElement("span"); meta.className = "thumb-meta";
    meta.textContent = `#${im.id}`;
    const b = document.createElement("span");
    b.className = "count"; b.textContent = im.n_annotations;
    if (!im.n_annotations) b.classList.add("zero");
    meta.appendChild(b);
    li.appendChild(t); li.appendChild(meta);
    li.onclick = () => openImage(im);
    if (image && im.id === image.id) li.classList.add("active");
    ul.appendChild(li);
  });
  if (!image && imgs.length) openImage(imgs[0]);
  if (!imgs.length) {
    document.getElementById("stage-empty").style.display = "";
    canvas.style.display = "none";
  }
}

async function openImage(im) {
  await flushEffort();
  image = im; selectedId = null; draft = null; smart = null;
  embedState = { imageId: null, pending: false };
  effort = { open: performance.now(), clicks: 0,
             mode: document.getElementById("mode").value };
  logEvent({ image_id: im.id, type: "image_open", mode: effort.mode });

  imgEl = new Image();
  imgEl.onload = async () => {
    canvas.width = im.width; canvas.height = im.height;
    document.getElementById("stage-empty").style.display = "none";
    canvas.style.display = "";
    annotations = await (await fetch(`api/images/${im.id}/annotations`)).json();
    redraw(); renderAnnList(); updateActiveImage();
  };
  imgEl.src = `api/images/${im.id}/file`;
}

function updateActiveImage() {
  document.querySelectorAll("#image-list li").forEach(li =>
    li.classList.toggle("active", li.dataset.id == image.id));
}

// ---------------- geometry helpers ----------------
function pos(e) {
  const r = canvas.getBoundingClientRect();
  return [(e.clientX - r.left) * (canvas.width / r.width),
          (e.clientY - r.top) * (canvas.height / r.height)];
}
function polyBBox(flat) {
  const xs = flat.filter((_, i) => i % 2 === 0), ys = flat.filter((_, i) => i % 2 === 1);
  const x = Math.min(...xs), y = Math.min(...ys);
  return [x, y, Math.max(...xs) - x, Math.max(...ys) - y];
}

// ---------------- mouse / keyboard ----------------
function onDown(e) {
  if (!image) return;
  const [x, y] = pos(e);
  if (tool === "smart") return onSmartClick(x, y, e);
  if (currentClassId == null) return;
  if (tool === "box") {
    draft = { type: "box", x0: x, y0: y, x1: x, y1: y };
  } else if (tool === "polygon") {
    effort.clicks++;
    if (!draft) draft = { type: "polygon", pts: [[x, y]] };
    else draft.pts.push([x, y]);
    redraw();
  }
}
function onMove(e) {
  if (!draft) return;
  const [x, y] = pos(e);
  if (draft.type === "box") { draft.x1 = x; draft.y1 = y; redraw(); }
  else if (draft.type === "polygon") redraw([x, y]);
}
function onUp(e) {
  if (draft && draft.type === "box") {
    effort.clicks++;
    const x = Math.min(draft.x0, draft.x1), y = Math.min(draft.y0, draft.y1);
    const w = Math.abs(draft.x1 - draft.x0), h = Math.abs(draft.y1 - draft.y0);
    draft = null;
    if (w > 3 && h > 3) saveAnnotation([x, y, w, h], null, "manual");
    else redraw();
  }
}
function onDblClick() { if (draft && tool === "polygon") finishPolygon(); }

function selectClassByIndex(i) {
  if (i < 0 || i >= classes.length) return;
  currentClassId = classes[i].id;
  document.getElementById("class-select").value = currentClassId;
  updateClassChip();
  toast(`class: ${classes[i].name}`);
}
function toggleHelp(show) {
  const ov = document.getElementById("help-overlay");
  if (!ov) return;
  if (show === undefined) show = ov.hidden;
  ov.hidden = !show;
}

function onKey(e) {
  if (e.key === "Escape" && !document.getElementById("help-overlay").hidden) {
    toggleHelp(false); return;
  }
  if (e.key === "Enter") {
    if (draft && tool === "polygon") finishPolygon();
    else if (smart && smart.preview) commitSmart();
  }
  if (e.key === "Escape") { draft = null; smart = null; redraw(); }
  // shortcuts (ignored while typing in a field)
  const t = document.activeElement;
  if (t && /INPUT|SELECT|TEXTAREA/.test(t.tagName)) return;
  if (e.key === "?") { toggleHelp(); return; }
  if (e.key === "b") selectTool("box");
  else if (e.key === "p") selectTool("polygon");
  else if (e.key === "m" && modelOK) selectTool("smart");
  else if (e.key === "a" && modelOK) preAnnotate();
  else if (e.key >= "1" && e.key <= "9") selectClassByIndex(parseInt(e.key) - 1);
  else if (e.key === "ArrowRight") nextImage(1);
  else if (e.key === "ArrowLeft") nextImage(-1);
  else if ((e.key === "Delete" || e.key === "Backspace") && selectedId != null) {
    e.preventDefault(); deleteSelected();
  }
}

function finishPolygon() {
  if (draft.pts.length < 3) { draft = null; redraw(); return; }
  const flat = draft.pts.flat();
  draft = null;
  saveAnnotation(polyBBox(flat), [flat], "manual");
}

// ---------------- AI: detector pre-annotation ----------------
async function preAnnotate() {
  if (!image || !modelOK) return;
  if (currentModel === "open_vocab" && !classes.length) {
    toast("Add at least one label first — open-vocab proposes boxes for your labels.", "err");
    return;
  }
  const btn = document.getElementById("preannotate");
  btn.disabled = true; btn.textContent = "Detecting…";
  const t0 = performance.now();
  try {
    const conf = parseFloat(document.getElementById("conf").value);
    const url = currentModel === "open_vocab"
      ? `api/images/${image.id}/detect_open?conf=${conf}`
      : `api/images/${image.id}/detect?conf=${conf}&model=${encodeURIComponent(currentModel)}`;
    const res = await fetch(url, { method: "POST" });
    if (!res.ok) throw new Error(await res.text());
    const data = await res.json();
    logEvent({ image_id: image.id, type: "preannotate", mode: "assisted",
               t_start: t0 / 1000, t_end: performance.now() / 1000,
               meta: { created: data.created.length,
                       skipped: data.skipped_unknown_classes } });
    annotations = await (await fetch(`api/images/${image.id}/annotations`)).json();
    redraw(); renderAnnList(); refreshCount(); refreshLabelCounts();
  } catch (err) {
    toast("Pre-annotation failed: " + err.message, "err");
  } finally {
    btn.disabled = false; btn.textContent = "Pre-annotate (AI)";
  }
}

// Batch: run the detector over every image in the project, then the user just
// pages through and accepts/corrects — no per-image Pre-annotate click.
async function preAnnotateAll() {
  if (!modelOK) { toast("Pre-annotate needs the model service running", "err"); return; }
  if (currentModel === "open_vocab" && !classes.length) {
    toast("Add at least one label first", "err"); return; }
  const pid = PROJECT || (currentProject && currentProject.id);
  if (!confirm("Run the detector over every image in this project? (skips images that already have annotations)")) return;
  const btn = document.getElementById("preannotate-all");
  btn.disabled = true; btn.textContent = "Pre-annotating…";
  try {
    const conf = parseFloat(document.getElementById("conf").value);
    const url = `api/projects/${pid}/preannotate_all?conf=${conf}` +
      (currentModel === "open_vocab" ? "&model=open_vocab" : `&model=${encodeURIComponent(currentModel)}`);
    const res = await fetch(url, { method: "POST" });
    if (!res.ok) throw new Error(await res.text());
    const d = await res.json();
    await loadImages();
    if (image) { annotations = await (await fetch(`api/images/${image.id}/annotations`)).json();
      redraw(); renderAnnList(); refreshCount(); refreshLabelCounts(); }
    toast(`Pre-annotated ${d.processed} image(s): ${d.proposals_created} proposals (skipped ${d.skipped_images})`, "ok");
  } catch (e) {
    toast("Pre-annotate all failed: " + e.message, "err");
  } finally {
    btn.disabled = !modelOK; btn.textContent = "Pre-annotate all";
  }
}

// Turn every box on the image into a SAM mask (box-prompted). Lets pre-annotate
// effectively produce masks: detect boxes, then one pass fills a mask per box.
async function maskBoxes() {
  if (!image) return;
  if (!modelOK) { toast("Masks need the model service running", "err"); return; }
  const boxOnly = annotations.filter(a => a.bbox && !(a.segmentation && a.segmentation.length));
  if (!boxOnly.length) { toast("No box-only annotations on this image to mask", "err"); return; }
  const btn = document.getElementById("mask-boxes");
  btn.disabled = true; btn.textContent = "Masking…";
  const t0 = performance.now();
  try {
    const res = await fetch(`api/images/${image.id}/mask_boxes`, { method: "POST" });
    if (!res.ok) throw new Error(await res.text());
    const data = await res.json();
    logEvent({ image_id: image.id, type: "mask_boxes", mode: "assisted",
               t_start: t0 / 1000, t_end: performance.now() / 1000,
               meta: { masked: data.count } });
    annotations = await (await fetch(`api/images/${image.id}/annotations`)).json();
    redraw(); renderAnnList();
    toast(data.count ? `Masked ${data.count} box${data.count > 1 ? "es" : ""}` : "Nothing to mask",
          data.count ? "ok" : "err");
  } catch (err) {
    toast("Masking failed: " + err.message, "err");
  } finally {
    btn.disabled = !modelOK; btn.textContent = "Masks from boxes";
  }
}

// ---------------- AI: review queue (active learning) ----------------
async function reviewQueue() {
  if (!image) return;
  if (!modelOK) { toast("Model offline — can't score uncertainty", "err"); return; }
  // Uncertainty ranking needs a real detector; the open-vocab prompt model
  // isn't in the registry, so fall back to a real detector for scoring.
  let scoreModel = currentModel;
  if (scoreModel === "open_vocab") {
    scoreModel = [...document.getElementById("model-select").options]
      .map(o => o.value).find(v => v !== "open_vocab") || "coco";
  }
  const btn = document.getElementById("queue-btn");
  btn.disabled = true; btn.textContent = "Scoring…";
  try {
    const r = await fetch(`api/queue?model=${encodeURIComponent(scoreModel)}${pq("&")}`, { method: "POST" });
    if (!r.ok) throw new Error(await r.text());
    const { queue } = await r.json();
    queueOrder = queue.map(q => q.image_id);
    await loadImages();
    toast(`Queue ready — most-uncertain images first (${queue.length})`, "ok");
  } catch (e) {
    toast("Queue failed: " + e.message, "err");
  } finally {
    btn.disabled = false; btn.textContent = "Review queue";
  }
}

function nextImage(dir) {
  if (!image || !imageOrder.length) return;
  const i = imageOrder.indexOf(image.id);
  const j = i + dir;
  if (j < 0 || j >= imageOrder.length) return;
  fetch(`api/images${pq("?")}`).then(r => r.json()).then(imgs => {
    const im = imgs.find(x => x.id === imageOrder[j]);
    if (im) openImage(im);
  });
}

// ---------------- AI: SAM click-to-mask ----------------
async function ensureEmbedded() {
  if (embedState.imageId === image.id) return true;
  if (embedState.pending) return false;
  embedState.pending = true;
  setHint("Preparing image for AI segmentation…");
  try {
    const r = await fetch(`api/images/${image.id}/embed`, { method: "POST" });
    if (!r.ok) throw new Error(await r.text());
    embedState.imageId = image.id;
    return true;
  } catch (e) {
    toast("Could not prepare image: " + e.message, "err");
    return false;
  } finally {
    embedState.pending = false; setHint();
  }
}

async function onSmartClick(x, y, e) {
  if (!modelOK) {
    toast("AI mask needs the model service — run “make dev-model”", "err"); return; }
  if (currentClassId == null) {
    toast("Add and select a label first, then click the object", "err"); return; }
  if (!smart || smart.imageId !== image.id)
    smart = { imageId: image.id, points: [], labels: [], preview: null };
  const positive = !(e.shiftKey || e.button === 2);  // shift/right-click = negative
  smart.points.push([x, y]); smart.labels.push(positive ? 1 : 0);
  effort.clicks++;
  if (!(await ensureEmbedded())) return;
  setHint("Segmenting…");
  try {
    const r = await fetch(`api/images/${image.id}/segment`, {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ points: smart.points, labels: smart.labels }) });
    if (!r.ok) throw new Error(await r.text());
    const { polygons } = await r.json();
    smart.preview = polygons;
    setHint("Add clicks to refine · Enter to accept · Esc to cancel");
  } catch (err) {
    setHint("Segment failed: " + err.message);
  }
  redraw();
}

function commitSmart() {
  if (!smart || !smart.preview || !smart.preview.length) return;
  const polys = smart.preview;
  const allFlat = polys.flat();
  const sess = smart; smart = null;
  // source 'edited' = AI-generated, human-confirmed
  saveAnnotation(polyBBox(allFlat), polys, "edited");
  logEvent({ image_id: image.id, type: "ai_mask", mode: "assisted",
             clicks: sess.points.length, vertices: allFlat.length / 2 });
}

// ---------------- drawing ----------------
function redraw(hoverPt) {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (imgEl.complete) ctx.drawImage(imgEl, 0, 0, canvas.width, canvas.height);
  for (const a of annotations) drawAnnotation(a, a.id === selectedId);
  if (draft) drawDraft(draft, hoverPt);
  if (smart) drawSmart(smart);
  const t = effort.open ? ((performance.now() - effort.open) / 1000).toFixed(1) : "0.0";
  const et = document.getElementById("effort-time");
  const ec = document.getElementById("effort-clicks");
  if (et) et.textContent = t + "s";
  if (ec) ec.textContent = effort.clicks;
}

// ---------------- toasts ----------------
function toast(msg, kind) {
  const el = document.createElement("div");
  el.className = "toast" + (kind ? " " + kind : "");
  el.textContent = msg;
  document.getElementById("toasts").appendChild(el);
  setTimeout(() => el.remove(), 3800);
}

function drawAnnotation(a, selected) {
  const color = classColors[a.class_id] || "#2563eb";
  const proposed = a.status === "proposed";
  const flashing = a.id === flashId && performance.now() < flashUntil;
  if (flashing) {   // halo pulse behind the shape when focused from the list
    const [fx, fy, fw, fh] = a.bbox;
    ctx.save(); ctx.strokeStyle = "#111827"; ctx.lineWidth = 5; ctx.globalAlpha = 0.5;
    ctx.strokeRect(fx - 3, fy - 3, fw + 6, fh + 6); ctx.restore();
  }
  ctx.lineWidth = (selected || flashing) ? 3 : 2;
  ctx.strokeStyle = color;
  ctx.fillStyle = color + (proposed ? "11" : "22");
  if (proposed) ctx.setLineDash([6, 4]);
  if (a.segmentation && a.segmentation.length) {
    for (const poly of a.segmentation) {
      ctx.beginPath();
      for (let i = 0; i < poly.length; i += 2)
        i === 0 ? ctx.moveTo(poly[i], poly[i+1]) : ctx.lineTo(poly[i], poly[i+1]);
      ctx.closePath(); ctx.fill(); ctx.stroke();
    }
  } else {
    const [x, y, w, h] = a.bbox;
    ctx.strokeRect(x, y, w, h); ctx.fillRect(x, y, w, h);
  }
  ctx.setLineDash([]);
  const [bx, by] = a.bbox;
  const name = (classes.find(c => c.id === a.class_id) || {}).name || "?";
  ctx.fillStyle = color; ctx.font = "13px sans-serif";
  const tag = proposed ? ` ?${a.confidence ? (a.confidence*100).toFixed(0)+"%" : ""}` : "";
  ctx.fillText(name + tag, bx + 2, by - 4);
}

function drawDraft(d, hoverPt) {
  ctx.lineWidth = 2; ctx.strokeStyle = "#111"; ctx.setLineDash([5, 4]);
  if (d.type === "box")
    ctx.strokeRect(Math.min(d.x0,d.x1), Math.min(d.y0,d.y1),
                   Math.abs(d.x1-d.x0), Math.abs(d.y1-d.y0));
  else {
    ctx.beginPath();
    d.pts.forEach((p, i) => i===0 ? ctx.moveTo(...p) : ctx.lineTo(...p));
    if (hoverPt) ctx.lineTo(...hoverPt);
    ctx.stroke();
    d.pts.forEach(p => { ctx.fillStyle = "#111"; ctx.fillRect(p[0]-2, p[1]-2, 4, 4); });
  }
  ctx.setLineDash([]);
}

function drawSmart(s) {
  if (s.preview) {
    ctx.lineWidth = 2; ctx.strokeStyle = "#16a34a"; ctx.fillStyle = "#16a34a33";
    for (const poly of s.preview) {
      ctx.beginPath();
      for (let i = 0; i < poly.length; i += 2)
        i === 0 ? ctx.moveTo(poly[i], poly[i+1]) : ctx.lineTo(poly[i], poly[i+1]);
      ctx.closePath(); ctx.fill(); ctx.stroke();
    }
  }
  s.points.forEach((p, i) => {
    ctx.fillStyle = s.labels[i] ? "#16a34a" : "#dc2626";
    ctx.beginPath(); ctx.arc(p[0], p[1], 4, 0, 7); ctx.fill();
    ctx.strokeStyle = "#fff"; ctx.lineWidth = 1; ctx.stroke();
  });
}

// ---------------- persistence ----------------
async function saveAnnotation(bbox, segmentation, source) {
  const payload = { class_id: currentClassId, bbox, segmentation,
                    source: source || "manual", status: "confirmed" };
  const res = await fetch(`api/images/${image.id}/annotations`,
    { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload) });
  const ann = await res.json();
  annotations.push(ann);
  logEvent({ image_id: image.id, annotation_id: ann.id, type: "create",
             mode: effort.mode, vertices: segmentation ? segmentation[0].length/2 : 0 });
  redraw(); renderAnnList(); refreshCount(); refreshLabelCounts();
}

async function acceptProposal(a, batch) {
  await fetch(`api/annotations/${a.id}`, {
    method: "PUT", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ class_id: a.class_id, bbox: a.bbox,
      segmentation: a.segmentation, source: "proposal", status: "confirmed",
      confidence: a.confidence }) });
  a.status = "confirmed";
  logEvent({ image_id: image.id, annotation_id: a.id, type: "accept", mode: "assisted" });
  if (!batch) { redraw(); renderAnnList(); refreshCount(); }
}

async function rejectProposal(a, batch) {
  await fetch(`api/annotations/${a.id}`, { method: "DELETE" });
  annotations = annotations.filter(x => x.id !== a.id);
  logEvent({ image_id: image.id, annotation_id: a.id, type: "reject", mode: "assisted" });
  if (!batch) { redraw(); renderAnnList(); refreshCount(); }
}

async function undoLast() {
  if (draft) { draft = null; redraw(); return; }
  if (smart) { smart = null; redraw(); return; }
  if (!annotations.length) return;
  await deleteAnnotationById(annotations[annotations.length - 1].id);
}
async function deleteSelected() { if (selectedId != null) await deleteAnnotationById(selectedId); }
async function deleteAnnotationById(id) {
  await fetch(`api/annotations/${id}`, { method: "DELETE" });
  annotations = annotations.filter(a => a.id !== id);
  if (selectedId === id) selectedId = null;
  logEvent({ image_id: image.id, annotation_id: id, type: "delete", mode: effort.mode });
  document.getElementById("delete-sel").disabled = selectedId == null;
  redraw(); renderAnnList(); refreshCount(); refreshLabelCounts();
}

function renderAnnList() {
  const ul = document.getElementById("ann-list");
  ul.innerHTML = "";
  const proposedCount = annotations.filter(a => a.status === "proposed").length;

  // controls: show the filter once there are annotations; bulk actions with proposals
  const controls = document.getElementById("ann-controls");
  const bulk = document.getElementById("bulk-actions");
  if (controls) controls.style.display = annotations.length ? "" : "none";
  if (bulk) bulk.style.display = proposedCount ? "" : "none";
  const onlyProposed = document.getElementById("filter-proposed");
  if (onlyProposed && !proposedCount) onlyProposed.checked = false;

  let list = annotations;
  if (onlyProposed && onlyProposed.checked) list = list.filter(a => a.status === "proposed");

  if (!list.length) {
    const li = document.createElement("li");
    li.className = "ann-empty";
    li.textContent = annotations.length ? "No annotations match the filter." : "No annotations yet.";
    ul.appendChild(li);
  }
  list.forEach(a => {
    const li = document.createElement("li");
    const name = (classes.find(c => c.id === a.class_id) || {}).name || "?";
    const sw = `<span class="swatch" style="background:${classColors[a.class_id]}"></span>`;
    const kind = a.segmentation && a.segmentation.length ? "mask" : "box";
    const conf = a.confidence != null ? ` <span class="muted">${(a.confidence*100).toFixed(0)}%</span>` : "";
    const left = document.createElement("span");
    left.innerHTML = `${sw}${name} <span class="muted">${kind}</span>${conf}`;
    li.appendChild(left);
    if (a.status === "proposed") {
      const box = document.createElement("span");
      const ok = document.createElement("button"); ok.textContent = "✓"; ok.title = "accept";
      ok.className = "btn mini"; ok.onclick = (e) => { e.stopPropagation(); acceptProposal(a); };
      const no = document.createElement("button"); no.textContent = "✕"; no.title = "reject";
      no.className = "btn mini btn-ghost"; no.onclick = (e) => { e.stopPropagation(); rejectProposal(a); };
      box.appendChild(ok); box.appendChild(no); li.appendChild(box);
    } else {
      const badge = document.createElement("span");
      badge.className = `state ${a.source}`; badge.textContent = a.source;
      li.appendChild(badge);
    }
    li.classList.toggle("selected", a.id === selectedId);
    left.onclick = () => focusAnnotation(a.id);
    ul.appendChild(li);
  });
}

function focusAnnotation(id) {
  selectedId = id;
  document.getElementById("delete-sel").disabled = false;
  flashId = id; flashUntil = performance.now() + 900;   // brief highlight pulse
  redraw(); renderAnnList();
  setTimeout(() => { if (image) redraw(); }, 950);      // clear the pulse
}

async function acceptAll() {
  const proposed = annotations.filter(a => a.status === "proposed");
  for (const a of proposed) await acceptProposal(a, true);
  redraw(); renderAnnList(); refreshCount(); refreshLabelCounts();
  toast(`Accepted ${proposed.length} proposal(s)`, "ok");
}
async function rejectAll() {
  const proposed = annotations.filter(a => a.status === "proposed");
  if (proposed.length && !confirm(`Reject all ${proposed.length} proposal(s)?`)) return;
  for (const a of proposed) await rejectProposal(a, true);
  redraw(); renderAnnList(); refreshCount(); refreshLabelCounts();
  toast(`Rejected ${proposed.length} proposal(s)`, "ok");
}

async function refreshCount() {
  const li = [...document.querySelectorAll("#image-list li")]
    .find(x => x.dataset.id == image.id);
  if (li) { const n = annotations.filter(a => a.status !== "rejected").length;
    const b = li.querySelector(".count"); b.textContent = n; b.classList.toggle("zero", !n); }
}

// ---------------- effort logging ----------------
function logEvent(ev) {
  fetch(`api/events`, { method: "POST",
    headers: { "Content-Type": "application/json" }, body: JSON.stringify(ev) });
}
async function flushEffort() {
  if (!image || !effort.open) return;
  const open = effort.open; effort.open = null;   // clear first: one image_done per image, no double-log
  await fetch(`api/events`, { method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ image_id: image.id, type: "image_done", mode: effort.mode,
      t_start: open / 1000, t_end: performance.now() / 1000, clicks: effort.clicks }) });
}
window.addEventListener("beforeunload", () => { flushEffort(); });

function setHint(msg) {
  document.getElementById("hint").textContent = msg ||
    "Pick a class, then draw a box, click a polygon, or use AI mask / Pre-annotate.";
}

init();
