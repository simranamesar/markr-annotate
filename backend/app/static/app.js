// Manual annotation tool. Vanilla JS + canvas; all drawing/editing/effort
// logic is ours. Boxes and polygons, select + delete, undo, and per-image
// effort logging (time, clicks) that feeds the manual-vs-assisted study.

const API = "";
const canvas = document.getElementById("canvas");
const ctx = canvas.getContext("2d");

let classes = [];
let classColors = {};
let currentClassId = null;
let tool = "box";
let image = null;          // {id, width, height}
let imgEl = new Image();
let annotations = [];      // loaded from server, each has id
let draft = null;          // in-progress shape
let selectedId = null;

// effort tracking for the current image
let effort = { open: null, clicks: 0, mode: "manual" };

const palette = ["#2563eb","#dc2626","#16a34a","#d97706","#7c3aed","#0891b2",
  "#db2777","#65a30d","#ea580c","#4f46e5","#0d9488","#be123c"];

// ---------------- setup ----------------
async function init() {
  classes = await (await fetch(`${API}/api/classes`)).json();
  const sel = document.getElementById("class-select");
  classes.forEach((c, i) => {
    classColors[c.id] = palette[i % palette.length];
    const o = document.createElement("option");
    o.value = c.id; o.textContent = c.name;
    sel.appendChild(o);
  });
  currentClassId = classes.length ? classes[0].id : null;
  sel.onchange = () => (currentClassId = parseInt(sel.value));

  document.querySelectorAll(".tool").forEach(b => {
    b.onclick = () => {
      document.querySelectorAll(".tool").forEach(x => x.classList.remove("active"));
      b.classList.add("active");
      tool = b.dataset.tool;
      draft = null; redraw();
    };
  });
  document.getElementById("undo").onclick = undoLast;
  document.getElementById("delete-sel").onclick = deleteSelected;
  document.getElementById("mode").onchange = e => { effort.mode = e.target.value; };
  document.getElementById("upload").onchange = handleUpload;

  canvas.addEventListener("mousedown", onDown);
  canvas.addEventListener("mousemove", onMove);
  canvas.addEventListener("mouseup", onUp);
  canvas.addEventListener("dblclick", onDblClick);
  window.addEventListener("keydown", e => {
    if (e.key === "Enter" && draft && tool === "polygon") finishPolygon();
    if (e.key === "Escape") { draft = null; redraw(); }
  });

  await loadImages();
}

// ---------------- images ----------------
async function handleUpload(e) {
  for (const file of e.target.files) {
    const fd = new FormData();
    fd.append("file", file);
    await fetch(`${API}/api/images`, { method: "POST", body: fd });
  }
  e.target.value = "";
  await loadImages();
}

async function loadImages() {
  const imgs = await (await fetch(`${API}/api/images`)).json();
  const ul = document.getElementById("image-list");
  ul.innerHTML = "";
  imgs.forEach(im => {
    const li = document.createElement("li");
    li.textContent = `#${im.id}`;
    const b = document.createElement("span");
    b.className = "badge"; b.textContent = im.n_annotations;
    li.appendChild(b);
    li.onclick = () => openImage(im);
    if (image && im.id === image.id) li.classList.add("active");
    ul.appendChild(li);
  });
  if (!image && imgs.length) openImage(imgs[0]);
}

async function openImage(im) {
  await flushEffort();                 // record effort on previous image
  image = im;
  selectedId = null; draft = null;
  effort = { open: performance.now(), clicks: 0, mode: document.getElementById("mode").value };
  logEvent({ image_id: im.id, type: "image_open", mode: effort.mode });

  imgEl = new Image();
  imgEl.onload = async () => {
    canvas.width = im.width; canvas.height = im.height;
    annotations = await (await fetch(`${API}/api/images/${im.id}/annotations`)).json();
    redraw(); renderAnnList(); updateActiveImage();
  };
  imgEl.src = `${API}/api/images/${im.id}/file`;
}

function updateActiveImage() {
  document.querySelectorAll("#image-list li").forEach(li => {
    li.classList.toggle("active", li.textContent.startsWith(`#${image.id}`));
  });
}

// ---------------- drawing ----------------
function pos(e) {
  const r = canvas.getBoundingClientRect();
  return [
    (e.clientX - r.left) * (canvas.width / r.width),
    (e.clientY - r.top) * (canvas.height / r.height),
  ];
}

function onDown(e) {
  if (!image || currentClassId == null) return;
  const [x, y] = pos(e);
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
  else if (draft.type === "polygon") { redraw(drawTo = [x, y]); }
}
let drawTo = null;
function onUp(e) {
  if (draft && draft.type === "box") {
    effort.clicks++;
    const x = Math.min(draft.x0, draft.x1), y = Math.min(draft.y0, draft.y1);
    const w = Math.abs(draft.x1 - draft.x0), h = Math.abs(draft.y1 - draft.y0);
    draft = null;
    if (w > 3 && h > 3) saveAnnotation([x, y, w, h], null);
    else redraw();
  }
}
function onDblClick() { if (draft && tool === "polygon") finishPolygon(); }

function finishPolygon() {
  if (draft.pts.length < 3) { draft = null; redraw(); return; }
  const xs = draft.pts.map(p => p[0]), ys = draft.pts.map(p => p[1]);
  const x = Math.min(...xs), y = Math.min(...ys);
  const w = Math.max(...xs) - x, h = Math.max(...ys) - y;
  const flat = draft.pts.flat();
  draft = null;
  saveAnnotation([x, y, w, h], [flat]);
}

function redraw(hoverPt) {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (imgEl.complete) ctx.drawImage(imgEl, 0, 0, canvas.width, canvas.height);
  for (const a of annotations) drawAnnotation(a, a.id === selectedId);
  if (draft) drawDraft(draft, hoverPt);
  const t = effort.open ? ((performance.now() - effort.open) / 1000).toFixed(1) : "0.0";
  document.getElementById("effort").textContent = `time: ${t}s · clicks: ${effort.clicks}`;
}

function drawAnnotation(a, selected) {
  const color = classColors[a.class_id] || "#2563eb";
  ctx.lineWidth = selected ? 3 : 2;
  ctx.strokeStyle = color;
  ctx.fillStyle = color + "22";
  if (a.segmentation && a.segmentation.length) {
    for (const poly of a.segmentation) {
      ctx.beginPath();
      for (let i = 0; i < poly.length; i += 2) {
        i === 0 ? ctx.moveTo(poly[i], poly[i+1]) : ctx.lineTo(poly[i], poly[i+1]);
      }
      ctx.closePath(); ctx.fill(); ctx.stroke();
    }
  } else {
    const [x, y, w, h] = a.bbox;
    ctx.strokeRect(x, y, w, h); ctx.fillRect(x, y, w, h);
  }
  const [bx, by] = a.bbox;
  const name = (classes.find(c => c.id === a.class_id) || {}).name || "?";
  ctx.fillStyle = color; ctx.font = "13px sans-serif";
  ctx.fillText(name + (a.source === "proposal" ? " ?" : ""), bx + 2, by - 4);
}

function drawDraft(d, hoverPt) {
  ctx.lineWidth = 2; ctx.strokeStyle = "#111"; ctx.setLineDash([5, 4]);
  if (d.type === "box") {
    ctx.strokeRect(Math.min(d.x0,d.x1), Math.min(d.y0,d.y1),
                   Math.abs(d.x1-d.x0), Math.abs(d.y1-d.y0));
  } else {
    ctx.beginPath();
    d.pts.forEach((p, i) => i===0 ? ctx.moveTo(...p) : ctx.lineTo(...p));
    if (hoverPt) ctx.lineTo(...hoverPt);
    ctx.stroke();
    d.pts.forEach(p => { ctx.fillStyle = "#111"; ctx.fillRect(p[0]-2, p[1]-2, 4, 4); });
  }
  ctx.setLineDash([]);
}

// ---------------- persistence ----------------
async function saveAnnotation(bbox, segmentation) {
  const payload = { class_id: currentClassId, bbox, segmentation, source: "manual" };
  const res = await fetch(`${API}/api/images/${image.id}/annotations`,
    { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload) });
  const ann = await res.json();
  annotations.push(ann);
  logEvent({ image_id: image.id, annotation_id: ann.id, type: "create",
             mode: effort.mode, vertices: segmentation ? segmentation[0].length/2 : 0 });
  redraw(); renderAnnList(); refreshCount();
}

async function undoLast() {
  if (draft) { draft = null; redraw(); return; }
  if (!annotations.length) return;
  const a = annotations[annotations.length - 1];
  await deleteAnnotationById(a.id);
}

async function deleteSelected() {
  if (selectedId != null) await deleteAnnotationById(selectedId);
}

async function deleteAnnotationById(id) {
  await fetch(`${API}/api/annotations/${id}`, { method: "DELETE" });
  annotations = annotations.filter(a => a.id !== id);
  if (selectedId === id) selectedId = null;
  logEvent({ image_id: image.id, annotation_id: id, type: "delete", mode: effort.mode });
  document.getElementById("delete-sel").disabled = selectedId == null;
  redraw(); renderAnnList(); refreshCount();
}

function renderAnnList() {
  const ul = document.getElementById("ann-list");
  ul.innerHTML = "";
  annotations.forEach(a => {
    const li = document.createElement("li");
    const name = (classes.find(c => c.id === a.class_id) || {}).name || "?";
    const sw = `<span class="swatch" style="background:${classColors[a.class_id]}"></span>`;
    const kind = a.segmentation && a.segmentation.length ? "mask" : "box";
    li.innerHTML = `<span>${sw}${name} <span class="muted">${kind}</span></span>` +
      `<span class="badge ${a.source}">${a.source}</span>`;
    li.classList.toggle("selected", a.id === selectedId);
    li.onclick = () => {
      selectedId = a.id;
      document.getElementById("delete-sel").disabled = false;
      redraw(); renderAnnList();
    };
    ul.appendChild(li);
  });
}

async function refreshCount() {
  // keep the sidebar count in sync without a full reload
  const li = [...document.querySelectorAll("#image-list li")]
    .find(x => x.textContent.startsWith(`#${image.id}`));
  if (li) li.querySelector(".badge").textContent =
    annotations.filter(a => a.status !== "rejected").length;
}

// ---------------- effort logging ----------------
function logEvent(ev) {
  fetch(`${API}/api/events`, { method: "POST",
    headers: { "Content-Type": "application/json" }, body: JSON.stringify(ev) });
}

async function flushEffort() {
  if (!image || !effort.open) return;
  const start = effort.open;
  const end = performance.now();
  await fetch(`${API}/api/events`, { method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      image_id: image.id, type: "image_done", mode: effort.mode,
      t_start: start / 1000, t_end: end / 1000, clicks: effort.clicks,
    }) });
}
window.addEventListener("beforeunload", () => { navigator.sendBeacon &&
  flushEffort(); });

// animate the timer
setInterval(() => { if (image) redraw(); }, 1000);

init();
