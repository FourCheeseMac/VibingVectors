// VibingVectors UI. Plain JS, no build step. Every panel calls one /api endpoint and draws what it returns.
"use strict";

const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const fmt = (n) => (n == null ? "—" : typeof n === "number" ? n.toLocaleString() : n);
const C = { s1: "#7E5BD6", s2: "#E0A800", s3: "#2E8B57", s4: "#2F6FC9", ink: "#121212", lav: "#EBDDFB", lavSoft: "#F5EEFD",
  violet: "#A88BF0", warn: "#FFC94D", err: "#FF6B57", dis: "#E9E4D6", page: "#FFFBEF", faint: "#8A8A8A" };

async function api(path, body) {
  const opt = body === undefined ? {} : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
  const r = await fetch(path, opt);
  const j = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail || r.statusText));
  return j;
}
const busy = (el, on) => { if (el) el.innerHTML = on ? '<span class="spinner"></span>' : ""; };
const errBox = (el, e) => { el.innerHTML = `<div class="errbox">${esc(e.message || e)}</div>`; };

// ------------------------------------------------------------------ tabs + segmented controls
$$("#tabs button").forEach((b) => b.addEventListener("click", () => showTab(b.dataset.tab)));
function showTab(name) {
  $$("#tabs button").forEach((x) => x.classList.toggle("active", x.dataset.tab === name));
  $$("section.tab").forEach((s) => s.classList.toggle("active", s.id === "tab-" + name));
  if (name === "storage") loadStorage();
  history.replaceState(null, "", "#" + name);
}
$$(".seg").forEach((seg) => seg.addEventListener("click", (e) => {
  const b = e.target.closest("button"); if (!b) return;
  $$("button", seg).forEach((x) => x.classList.toggle("on", x === b));
}));
const segVal = (id) => $(`#${id} button.on`).dataset.v;

// ------------------------------------------------------------------ shared renderers
function renderTrace(trace, title) {
  if (!trace) return "";
  const rows = trace.steps.map((s) => `<div class="tstep"><span class="t">${s.t_ms.toFixed(2)} ms</span>
    <span class="ph ph-${esc(s.phase)}">${esc(s.phase)}</span><span>${esc(s.message)}</span></div>`).join("");
  return `<div class="trace"><div class="head"><span class="label">${esc(title || trace.operation)}</span>
    <span class="mono small">${trace.elapsed_ms.toFixed(1)} ms total</span></div>${rows}</div>`;
}

function metaChips(m) {
  const out = [];
  if (m.do_not_drive) out.push('<span class="pill err">DO NOT DRIVE</span>');
  if (m.park_outside) out.push('<span class="pill warn">PARK OUTSIDE</span>');
  if (m.chunk_type) out.push(`<span class="chip">${esc(m.chunk_type)}</span>`);
  if (m.makes?.length) out.push(`<span class="chip">${esc(m.makes.slice(0, 4).join(", "))}${m.makes.length > 4 ? " +" + (m.makes.length - 4) : ""}</span>`);
  if (m.year_min) out.push(`<span class="chip">${m.year_min === m.year_max ? m.year_min : m.year_min + "–" + m.year_max}</span>`);
  if (m.component) out.push(`<span class="chip">${esc(m.component)}</span>`);
  if (m.units_affected) out.push(`<span class="chip">${fmt(m.units_affected)} units</span>`);
  if (m.completion_rate != null) out.push(`<span class="chip">${Math.round(m.completion_rate * 100)}% fixed</span>`);
  return out.join("");
}

function renderHits(hits, opts = {}) {
  if (!hits.length) return '<div class="warnbox">No results. (Too strict a filter? Everything deleted?)</div>';
  const max = Math.max(...hits.map((h) => Math.abs(h.score || 0)), 1e-9);
  return hits.map((h, i) => {
    const ranks = [];
    if (h.vector_rank) ranks.push(`<span class="pill lav" title="rank in the vector results">vec #${h.vector_rank}${h.vector_score != null ? " · cos " + h.vector_score.toFixed(3) : ""}</span>`);
    if (h.keyword_rank) ranks.push(`<span class="pill" title="rank in the BM25 results">kw #${h.keyword_rank}${h.keyword_score != null ? " · bm25 " + h.keyword_score.toFixed(1) : ""}</span>`);
    const inExact = opts.exact ? (opts.exact.includes(h.id) ? '<span class="pill ok" title="also in the exact top-k">✓ exact</span>' : '<span class="pill warn" title="not in the exact top-k — an approximation miss">≈ approx</span>') : "";
    const doc = (h.document || "").split("\n");
    return `<div class="hit"><div class="head"><span class="label">${opts.cite ? "[" + (i + 1) + "]" : "#" + (i + 1)}</span>
      <span class="id" data-rec="${esc(h.id)}">${esc(h.id)}</span>
      <span class="bar" title="score ${h.score}"><i style="width:${Math.max(4, (Math.abs(h.score) / max) * 100)}%"></i></span>
      <span class="mono small">${h.score?.toFixed ? h.score.toFixed(4) : h.score}</span>${ranks.join("")}${inExact}<span class="faint small mono">slot ${h.slot}</span></div>
      <div>${metaChips(h.metadata || {})}</div>
      <div class="doc mt">${esc(doc.slice(1).join("\n") || doc[0])}</div></div>`;
  }).join("");
}

document.addEventListener("click", (e) => {
  const r = e.target.closest("[data-rec]"); if (r) openRecord(r.dataset.rec);
  if (e.target.id === "modal") $("#modal").classList.remove("open");
});

async function openRecord(id) {
  const m = $("#modal"), body = $("#modalBody");
  body.innerHTML = '<span class="spinner"></span>'; m.classList.add("open");
  try {
    const j = await api("/api/record/" + encodeURIComponent(id));
    const r = j.record, rc = j.recall;
    let html = `<div class="row"><h3 class="grow" style="margin:0">${esc(r.id)}</h3><button class="btn" onclick="document.getElementById('modal').classList.remove('open')">Close</button></div>
      <p class="small muted">Stored in slot ${r.slot}. This is one <b>chunk</b>; below is the full recall it came from.</p>
      <pre class="box">${esc(r.document)}</pre>`;
    if (rc) {
      const veh = Object.entries(rc.vehicles).map(([mk, ms]) => `<b>${esc(mk)}</b>: ` + Object.entries(ms).map(([md, ys]) => `${esc(md)} ${ys.length ? (ys[0] === ys[ys.length - 1] ? ys[0] : ys[0] + "–" + ys[ys.length - 1]) : ""}`).join(", ")).join("<br>");
      html += `<h3 class="mt">Recall ${esc(rc.campno)}</h3><div class="kv">
        <span>manufacturer</span><span>${esc(rc.manufacturer)}</span><span>reported</span><span>${esc(rc.report_date)}</span>
        <span>units affected</span><span>${fmt(rc.units_affected)}</span><span>components</span><span>${esc(rc.components.join("; "))}</span>
        <span>remedied</span><span>${rc.completion_rate != null ? Math.round(rc.completion_rate * 100) + "% (" + fmt(rc.remedied) + " of " + fmt(rc.involved) + ")" : "no quarterly reports"}</span>
        <span>vehicles</span><span class="small">${veh}</span>
        <span>defect</span><span class="small">${esc(rc.defect)}</span><span>consequence</span><span class="small">${esc(rc.consequence)}</span>
        <span>remedy</span><span class="small">${esc(rc.remedy)}</span>
        ${rc.documents.length ? `<span>documents</span><span class="small">${rc.documents.slice(0, 8).map(esc).join("<br>")}</span>` : ""}</div>`;
    }
    if (j.links) {
      html += `<h3 class="mt">Its HNSW links</h3><p class="small muted">The nodes this one is connected to on each layer it lives on. Click to hop.</p>` +
        j.links.map((ls, l) => `<div class="mt"><span class="label">layer ${l} · ${ls.length} links</span><div>${ls.map((n) => `<span class="chip click" data-rec="${esc(n.id)}" title="slot ${n.slot}">${esc(n.id)}${n.deleted ? " ✝" : ""}</span>`).join("")}</div></div>`).join("");
    }
    body.innerHTML = html;
  } catch (e) { errBox(body, e); }
}

// ------------------------------------------------------------------ 0 overview
function pipelineSvg() {
  const box = (x, y, w, t, sub, fill) => `<g><rect x="${x + 4}" y="${y + 4}" width="${w}" height="54" fill="${C.ink}"/>
    <rect x="${x}" y="${y}" width="${w}" height="54" fill="${fill || "#fff"}" stroke="${C.ink}" stroke-width="2"/>
    <text x="${x + w / 2}" y="${y + 23}" text-anchor="middle" font-size="13" font-weight="600" fill="${C.ink}">${t}</text>
    <text x="${x + w / 2}" y="${y + 41}" text-anchor="middle" font-size="11" fill="#4F4F4F">${sub}</text></g>`;
  const arr = (x1, y1, x2, y2) => `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="${C.ink}" stroke-width="2" marker-end="url(#ah)"/>`;
  const W = 118, G = 26, xs = [0, 1, 2, 3, 4].map((i) => 6 + i * (W + G));
  const top = ["NHTSA files|330k rows", "group|30k recalls", "chunk|~59k chunks", "embed|384-d vectors", "vector DB|WAL+HNSW+BM25"];
  const bot = ["question|plain English", "understand|make/year filter", "embed|query vector", "retrieve|top-k chunks", "LLM|answer + cites"];
  let s = `<svg viewBox="0 0 730 210" width="100%"><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="${C.ink}"/></marker></defs>`;
  s += `<text x="6" y="14" font-size="11" fill="#4F4F4F" letter-spacing="1">INDEXING · ONCE</text>`;
  s += `<text x="6" y="124" font-size="11" fill="#4F4F4F" letter-spacing="1">QUERYING · EVERY QUESTION</text>`;
  top.forEach((t, i) => { const [a, b] = t.split("|"); s += box(xs[i], 22, W, a, b, i === 4 ? C.lav : "#fff"); if (i) s += arr(xs[i - 1] + W + 4, 49, xs[i] - 3, 49); });
  bot.forEach((t, i) => { const [a, b] = t.split("|"); s += box(xs[i], 132, W, a, b, i === 4 ? C.lav : "#fff"); if (i) s += arr(xs[i - 1] + W + 4, 159, xs[i] - 3, 159); });
  s += `<line x1="${xs[4] + W / 2}" y1="80" x2="${xs[3] + W / 2 + 20}" y2="129" stroke="${C.s1}" stroke-width="2.5" stroke-dasharray="5 4" marker-end="url(#ah)"/>`;
  return s + "</svg>";
}

function statTile(label, v, d) { return `<div class="stat"><div class="label">${esc(label)}</div><div class="v">${v}</div>${d ? `<div class="d">${d}</div>` : ""}</div>`; }

async function loadOverview() {
  $("#pipelineSvg").innerHTML = pipelineSvg();
  let j;
  try { j = await api("/api/stats"); } catch (e) { errBox($("#ovStats"), e); return; }
  if (!j.ready) {
    $("#ovStats").innerHTML = `<div class="warnbox" style="grid-column:1/-1">No collection in <code>${esc(j.db_path)}</code> yet. Run
      <code>python -m vibingvectors ingest</code> (full data, ~10 min) or <code>python -m vibingvectors ingest --since 2020</code> (quick), then reload.</div>`;
    return;
  }
  const s = j.stats, h = s.indexes.hnsw;
  $("#statusPills").innerHTML = `<span class="pill lav">${fmt(s.live)} vectors</span><span class="pill">${s.dim}-d · ${esc(s.metric)}</span>
    <span class="pill">${esc(s.embedder || "")}</span>${j.claude ? '<span class="pill ok">Claude: on</span>' : '<span class="pill off" title="run `ant auth login` or set ANTHROPIC_API_KEY, then restart">Claude: offline mode</span>'}`;
  $("#ovStats").innerHTML = [
    statTile("chunks (live vectors)", fmt(s.live), `${fmt(s.tombstones)} tombstoned · ${fmt(s.slots)} slots used`),
    statTile("vector memory", s.vector_mb + " MB", `${fmt(s.live)} × ${s.dim} × 4 bytes (float32)`),
    statTile("HNSW layers", h ? h.layer_sizes.length : "—", h ? "nodes per layer: " + h.layer_sizes.map(fmt).join(" → ") : ""),
    statTile("avg links (layer 0)", h ? h.avg_degree_layer0 : "—", h ? `M=${h.M}, max ${h.M * 2} on layer 0` : ""),
    statTile("keyword vocabulary", fmt(s.bm25.vocabulary), `distinct words in the BM25 inverted index`),
    statTile("WAL since snapshot", fmt(s.wal_bytes) + " B", `last LSN ${fmt(s.wal_last_lsn)}, snapshot covers ≤ ${fmt(s.snapshot_lsn)}`),
  ].join("");
  $("#ovOpenTrace").innerHTML = renderTrace(j.open_trace, "open collection");
  const max = j.top_makes[0]?.[1] || 1;
  $("#ovMakes").innerHTML = j.top_makes.slice(0, 15).map(([m, n]) => `<div class="row" style="gap:8px;margin:3px 0">
    <span class="mono small" style="width:150px">${esc(m)}</span><span style="flex:1;height:14px;border:1.5px solid ${C.ink};background:${C.page};position:relative">
    <i style="position:absolute;inset:0 auto 0 0;width:${(n / max) * 100}%;background:${C.s1}"></i></span><span class="mono small" style="width:60px;text-align:right">${fmt(n)}</span></div>`).join("") +
    `<p class="small faint mt">Counts are chunks whose recall lists that make (≈2 chunks per recall).</p>`;
  $("#aSamples").innerHTML = j.samples.map((q) => `<span class="chip click" data-q="${esc(q)}">${esc(q)}</span>`).join("");
}
$("#aSamples").addEventListener("click", (e) => { const c = e.target.closest("[data-q]"); if (c) { $("#aQ").value = c.dataset.q; runAsk(); } });

// ------------------------------------------------------------------ 1 embed
$$("[data-pair]").forEach((c) => c.addEventListener("click", () => { const [a, b] = c.dataset.pair.split("|"); $("#embA").value = a; $("#embB").value = b; runEmbed(); }));
$("#embGo").addEventListener("click", runEmbed);

function vecStrip(v) {
  const m = Math.max(...v.map(Math.abs), 1e-9);
  return `<div class="vecstrip">${v.map((x, i) => { const a = Math.min(1, Math.abs(x) / m); const col = x >= 0 ? `rgba(126,91,214,${a})` : `rgba(224,168,0,${a})`;
    return `<i title="dim ${i}: ${x.toFixed(4)}" style="background:linear-gradient(${col},${col}),#fff"></i>`; }).join("")}</div>`;
}
function tokensHtml(toks) {
  return `<div class="tokens">${toks.map((t) => `<span class="tok ${t.startsWith("[") ? "special" : t.startsWith("##") ? "piece" : ""}">${esc(t)}</span>`).join("")}</div>`;
}
function embCard(title, ex, note) {
  return `<div class="card"><div class="row"><h3 class="grow" style="margin:0">${esc(title)}</h3><span class="pill">${esc(ex.embedder)} · ${ex.dim}-d</span></div>
    ${note ? `<p class="small muted">${note}</p>` : ""}
    <div class="label mt">how it was made</div><ol class="small" style="margin:6px 0 0 18px;padding:0">${ex.steps.map((s) => `<li>${esc(s.replace(/^\d\.\s*/, ""))}</li>`).join("")}</ol>
    ${ex.tokens?.length ? `<div class="label mt">${ex.embedder.startsWith("hash") ? "features" : "tokens"} (grey = special, lavender = word-piece continuation)</div>${tokensHtml(ex.tokens)}` : ""}
    <div class="label mt">the vector (384 numbers; purple = positive, yellow = negative; hover for values)</div>${vecStrip(ex.vector)}
    <p class="mono small faint mt">[${ex.vector.slice(0, 8).map((x) => x.toFixed(3)).join(", ")}, … ]</p></div>`;
}
async function runEmbed() {
  const a = $("#embA").value.trim(), b = $("#embB").value.trim();
  busy($("#embBusy"), true);
  try {
    const j = await api("/api/embed", { text: a, text2: b || null });
    let out = embCard("Text A · MiniLM", j.minilm, "A real sentence-embedding model.");
    if (j.minilm2) out += embCard("Text B · MiniLM", j.minilm2);
    out += embCard("Text A · hashing (toy)", j.hashing, "Same text through the toy embedder: compare the tokens — it only sees whole words.");
    $("#embOut").innerHTML = out;
    if (j.similarity) {
      const bar = (lbl, v, c) => `<div class="row mt"><span class="mono small" style="width:120px">${lbl}</span>
        <span style="flex:1;height:22px;border:2px solid ${C.ink};position:relative;background:${C.page}"><i style="position:absolute;inset:0 auto 0 0;width:${Math.max(0, v) * 100}%;background:${c}"></i></span>
        <span class="mono" style="width:70px;text-align:right">${v.toFixed(3)}</span></div>`;
      $("#embSim").style.display = "";
      $("#embSim").innerHTML = `<h3>Cosine similarity of A and B</h3>${bar("MiniLM", j.similarity.minilm, C.s1)}${bar("hashing", j.similarity.hashing, C.s2)}
        <p class="small muted mt">For MiniLM, unrelated sentences usually score below ~0.2, related ones 0.3–0.6, and near-paraphrases 0.7+. The hashing embedder scores
        roughly by <i>shared words</i>, so paraphrases with different words score near 0 — that gap is what the neural model adds.</p>`;
    }
  } catch (e) { errBox($("#embOut"), e); }
  busy($("#embBusy"), false);
}

// ------------------------------------------------------------------ 2 search
$("#sEf").addEventListener("input", () => ($("#sEfV").textContent = $("#sEf").value));
$("#sNp").addEventListener("input", () => ($("#sNpV").textContent = $("#sNp").value));
$("#sGo").addEventListener("click", runSearch);
$("#sQ").addEventListener("keydown", (e) => e.key === "Enter" && runSearch());

function scatter(points) {
  const W = 520, H = 360, P = 22;
  const X = (x) => P + ((x + 1) / 2) * (W - 2 * P), Y = (y) => P + ((1 - (y + 1) / 2)) * (H - 2 * P);
  const q = points.find((p) => p.kind === "query");
  let s = `<svg class="viz" viewBox="0 0 ${W} ${H}">`;
  points.filter((p) => p.kind === "hit").forEach((p) => s += `<line x1="${X(q.x)}" y1="${Y(q.y)}" x2="${X(p.x)}" y2="${Y(p.y)}" stroke="${C.violet}" stroke-width="1.2"/>`);
  for (const p of points.filter((p) => p.kind === "near")) s += `<circle cx="${X(p.x)}" cy="${Y(p.y)}" r="5" fill="${C.dis}" stroke="${C.ink}" stroke-width="1"><title>${esc(p.label)}</title></circle>`;
  for (const p of points.filter((p) => p.kind === "hit")) s += `<circle cx="${X(p.x)}" cy="${Y(p.y)}" r="7" fill="${C.s1}" stroke="${C.ink}" stroke-width="1.5" data-rec="${esc(p.id)}" style="cursor:pointer"><title>${esc(p.label)}</title></circle>`;
  s += `<rect x="${X(q.x) - 8}" y="${Y(q.y) - 8}" width="16" height="16" fill="${C.warn}" stroke="${C.ink}" stroke-width="2" transform="rotate(45 ${X(q.x)} ${Y(q.y)})"><title>query</title></rect>`;
  return s + "</svg>";
}

async function runSearch() {
  let where = null;
  const wt = $("#sWhere").value.trim();
  if (wt) { try { where = JSON.parse(wt); } catch { errBox($("#sInfo"), "Filter is not valid JSON"); return; } }
  const body = { query: $("#sQ").value, k: +$("#sK").value, mode: segVal("sMode"), index: segVal("sIndex"), where,
    auto_filter: $("#sAuto").checked, ef_search: +$("#sEf").value, nprobe: +$("#sNp").value };
  $("#sInfo").innerHTML = '<span class="spinner"></span>';
  try {
    const j = await api("/api/search", body);
    const comps = j.trace.extra?.distance_computations;
    const total = j.trace.steps.find((s) => s.phase === "filter")?.data?.total;
    let info = `<div class="row mb">
      <span class="pill">${body.mode} · ${body.mode === "keyword" ? "BM25" : body.index}</span>
      <span class="pill">embed ${j.embed_ms.toFixed(0)} ms</span><span class="pill">search ${j.trace.elapsed_ms.toFixed(1)} ms</span>
      ${comps ? `<span class="pill lav">${fmt(comps)} distance calcs of ${fmt(total)} vectors</span>` : ""}
      ${j.recall_vs_exact != null ? `<span class="pill ${j.recall_vs_exact >= 0.999 ? "ok" : "warn"}">recall vs exact: ${Math.round(j.recall_vs_exact * 100)}%</span>` : ""}</div>`;
    if (j.where) info += `<div class="explain mb small"><b>Filter applied:</b> <code>${esc(JSON.stringify(j.where))}</code>${j.analysis ? ` — pulled from your query: ${esc(JSON.stringify(j.analysis))}` : ""}</div>`;
    $("#sInfo").innerHTML = info;
    $("#sHits").innerHTML = renderHits(j.hits, { exact: body.mode === "vector" ? j.exact_ids : null });
    $("#sMap").innerHTML = body.mode === "keyword" ? '<p class="small muted">Keyword search has no vectors to draw — BM25 scores words, not positions.</p>' : scatter(j.map);
    $("#sTrace").innerHTML = renderTrace(j.trace, "query trace");
  } catch (e) { errBox($("#sInfo"), e); }
}

// ------------------------------------------------------------------ 3 ask
$("#aGo").addEventListener("click", runAsk);
$("#aQ").addEventListener("keydown", (e) => e.key === "Enter" && runAsk());

function stage(n, title, inner, sub) {
  return `<div class="card"><div class="stage"><div class="num">${n}</div><div><h3 style="margin:6px 0 4px">${title}</h3>
    ${sub ? `<p class="small muted">${sub}</p>` : ""}${inner}</div></div></div>`;
}
async function runAsk() {
  const out = $("#aOut");
  out.innerHTML = '<div class="card"><span class="spinner"></span> retrieving' + (segVal("aLLM") !== "offline" ? " and generating…" : "…") + "</div>";
  try {
    const j = await api("/api/ask", { question: $("#aQ").value, k: +$("#aK").value, mode: segVal("aMode"), llm: segVal("aLLM"), auto_filter: $("#aAuto").checked });
    const a = j.analysis, t = j.timings;
    const found = [a.makes.length ? "makes " + a.makes.join(", ") : "", a.models.length ? "models " + a.models.join(", ") : "", a.years.length ? "years " + a.years.join(", ") : ""].filter(Boolean).join(" · ");
    let html = stage(1, "Understand the question",
      `<div class="kv"><span>found</span><span>${found ? esc(found) : "no makes/years — pure semantic search"}</span>
       <span>filter used</span><span><code>${esc(j.filter ? JSON.stringify(j.filter) : "none")}</code> (${esc(j.filter_label)})</span>
       ${j.relaxed.length ? `<span>relaxed</span><span>${j.relaxed.map((r) => `“${esc(r.filter)}” matched only ${r.results} chunks → loosened`).join("; ")}</span>` : ""}</div>`,
      `Facts in the question (makes, models, years) become hard metadata filters, because embeddings treat “2016” and “2008” as nearly the same. (${t.understand_ms.toFixed(0)} ms)`);
    html += stage(2, "Embed the question",
      `<p class="mono small">[${j.query_vector_preview.map((x) => x.toFixed(3)).join(", ")}, … 368 more]</p>`,
      `Same model as the documents — vectors from different models live in different spaces and can't be compared. (${t.embed_ms.toFixed(0)} ms)`);
    html += stage(3, "Retrieve + de-duplicate",
      `<details><summary>search trace</summary>${renderTrace(j.trace, "retrieval")}</details><div class="mt">${renderHits(j.hits, { cite: true })}</div>`,
      `${j.hits_before_dedupe} chunks came back from ${esc(segVal("aMode"))} search; keeping the best chunk per recall leaves ${j.hits.length} sources. (${t.search_ms.toFixed(0)} ms)`);
    html += stage(4, "Build the prompt",
      `<details><summary>system prompt</summary><pre class="box">${esc(j.prompt.system)}</pre></details>
       <details open><summary>user message (sources + question)</summary><pre class="box">${esc(j.prompt.user)}</pre></details>`,
      `≈${fmt(j.prompt.approx_tokens)} tokens. The model only sees what's in here — that's the whole trick.`);
    const ansHtml = esc(j.answer).replace(/\[(\d+)\]/g, (m, n) => { const h = j.hits[+n - 1]; return h ? `<span class="cite" data-rec="${esc(h.id)}" title="${esc(h.id)}">${n}</span>` : m; });
    html += stage(5, "Generate the answer",
      `${j.error ? `<div class="warnbox mb">${esc(j.error)}</div>` : ""}<div class="answer">${ansHtml}</div>
       <div class="row mt"><span class="pill lav">${esc(j.model)}</span>${j.usage ? `<span class="pill">${fmt(j.usage.input_tokens)} in / ${fmt(j.usage.output_tokens)} out tokens</span>` : ""}<span class="pill">${t.generate_ms.toFixed(0)} ms</span></div>`,
      j.model.startsWith("offline") ? "No LLM configured, so this is an extractive answer: the top passages verbatim. Run <code>ant auth login</code> (or set ANTHROPIC_API_KEY) and restart to have Claude write the answer." : "Claude writes from the sources only and cites them. Click a citation to open the source.");
    out.innerHTML = html;
  } catch (e) { errBox(out, e); }
}

// ------------------------------------------------------------------ 4 write
const wBody = () => ({ id: $("#wId").value.trim(), make: $("#wMake").value, model: $("#wModel").value, year: +$("#wYear").value,
  component: $("#wComp").value, defect: $("#wDefect").value, consequence: $("#wCons").value, remedy: $("#wRem").value });
$("#wIns").addEventListener("click", async () => {
  const out = $("#wOut"); out.innerHTML = '<div class="card"><span class="spinner"></span></div>';
  try {
    const j = await api("/api/insert", wBody());
    let html = `<div class="${j.updated ? "warnbox" : "okbox"}">${j.updated ? "Updated" : "Inserted"} <b>${esc(j.id)}</b> into slot ${j.slot}.
      ${j.updated ? "Because the id already existed, the old slot was tombstoned and a new one written — vector DBs almost never update in place." : ""}</div>`;
    html += renderTrace(j.trace, "upsert trace");
    if (j.links) html += `<div class="card"><h3>Wired into the graph</h3><p class="small muted">The new node's neighbours, chosen by the HNSW heuristic (close, but in diverse directions):</p>` +
      j.links.map((l) => `<div class="mt"><span class="label">layer ${l.layer}</span><div>${l.neighbors.map((n) => `<span class="chip click" data-rec="${esc(n.id)}" title="${esc(n.component)}">${esc(n.id)}</span>`).join("")}</div></div>`).join("") + "</div>";
    html += `<div class="card"><h3>Its nearest neighbours (exact)</h3>${renderHits(j.nearest.filter((n) => n.id !== j.id).slice(0, 4))}</div>`;
    out.innerHTML = html;
  } catch (e) { errBox(out, e); }
});
$("#wDel").addEventListener("click", async () => {
  const out = $("#wOut"); out.innerHTML = '<div class="card"><span class="spinner"></span></div>';
  try {
    const j = await api("/api/delete", { id: $("#wId").value.trim() });
    out.innerHTML = `<div class="${j.deleted ? "okbox" : "warnbox"}">${j.deleted ? "Deleted " + esc($("#wId").value) : "Nothing deleted — that id doesn't exist (already deleted?)"}.
      Tombstones now: ${fmt(j.stats.tombstones)}.</div>` + renderTrace(j.trace, "delete trace");
  } catch (e) { errBox(out, e); }
});
$("#wFind").addEventListener("click", () => {
  $("#sQ").value = "car can't stop in winter"; $("#sWhere").value = ""; $("#sAuto").checked = false; showTab("search"); runSearch();
});

// ------------------------------------------------------------------ 5 hnsw
let hData = null, hTimer = null;
$("#hGo").addEventListener("click", runHnsw);
$("#hPlay").addEventListener("click", () => hData && animateHnsw());
$("#hQ").addEventListener("keydown", (e) => e.key === "Enter" && runHnsw());

function layerSvg(L, pathLayer, uid) {
  const W = 1180, H = L.layer === 0 ? 520 : 300, P = 20;
  const X = (x) => P + ((x + 1) / 2) * (W - 2 * P), Y = (y) => P + (1 - (y + 1) / 2) * (H - 2 * P);
  const del = new Set(L.deleted);
  let s = `<svg class="viz" viewBox="0 0 ${W} ${H}" id="${uid}">`;
  for (const [a, b] of L.edges) { const pa = L.pos[a], pb = L.pos[b]; if (pa && pb) s += `<line x1="${X(pa[0])}" y1="${Y(pa[1])}" x2="${X(pb[0])}" y2="${Y(pb[1])}" stroke="#cfc8b8" stroke-width="1"/>`; }
  s += `<g class="pathlines"></g>`;
  for (const n of L.nodes) { const p = L.pos[n]; if (!p) continue;
    s += `<circle cx="${X(p[0])}" cy="${Y(p[1])}" r="${L.layer === 0 ? 4 : 5}" fill="${del.has(n) ? C.err : "#fff"}" stroke="${C.ink}" stroke-width="1.2" data-slot="${n}" data-rec="${esc((L.labels[n] || "").split(" · ")[0])}" style="cursor:pointer"><title>slot ${n} · ${esc(L.labels[n])}</title></circle>`; }
  if (L.query_pos) { const qx = X(L.query_pos[0]), qy = Y(L.query_pos[1]); s += `<rect x="${qx - 8}" y="${qy - 8}" width="16" height="16" fill="${C.warn}" stroke="${C.ink}" stroke-width="2" transform="rotate(45 ${qx} ${qy})"><title>query</title></rect>`; }
  return s + "</svg>";
}
async function runHnsw() {
  const out = $("#hLayers"); out.innerHTML = '<div class="card"><span class="spinner"></span> searching and laying out the graph…</div>';
  try {
    hData = await api("/api/hnsw", { query: $("#hQ").value });
    const st = hData.stats;
    $("#hStats").innerHTML = `<span class="pill lav">${fmt(st.nodes)} nodes</span><span class="pill">M=${st.M}</span><span class="pill">ef_construction=${st.ef_construction}</span>
      <span class="pill">entry point: slot ${st.entry_point}</span><span class="pill">nodes per layer: ${st.layer_sizes.map(fmt).join(" → ")}</span>`;
    out.innerHTML = hData.layers.map((L, i) => {
      const p = hData.path?.find((x) => x.layer === L.layer);
      const desc = L.layer === 0
        ? `Every node lives here. The search runs a <b>beam search</b> (keeps the best ef candidates) starting from where the layer above left off. Shown: the ${L.nodes.length} nodes nearest the search's path, out of ${fmt(L.total_on_layer)}.`
        : `${fmt(L.total_on_layer)} nodes. A <b>greedy</b> walk: jump to whichever neighbour is closest to the query, stop when none is closer.${L.nodes.length < L.total_on_layer ? ` Showing ${L.nodes.length} around the path.` : ""}`;
      return `<div class="card"><div class="row"><h3 class="grow" style="margin:0">Layer ${L.layer}</h3>
        ${p ? `<span class="pill lav">visited ${p.visited.length}${p.visited.length >= 600 ? "+" : ""} nodes · slot ${p.from} → ${p.to}</span>` : ""}</div>
        <p class="small muted">${desc}</p>${layerSvg(L, p, "hl" + i)}</div>`;
    }).join("") + `<div class="card"><h3>Results</h3>${renderHits(hData.hits || [])}</div>
      <div class="legend"><span style="--c:${C.warn}">query</span><span style="--c:${C.violet}">visited during search (distance computed)</span><span style="--c:${C.s1}">greedy path / final results</span><span style="--c:${C.err}">tombstoned (deleted, still routes traffic)</span></div>`;
    animateHnsw();
  } catch (e) { errBox(out, e); }
}
function animateHnsw() {
  clearTimeout(hTimer);
  const steps = [];
  hData.layers.forEach((L, i) => {
    const p = hData.path?.find((x) => x.layer === L.layer); if (!p) return;
    const svg = $("#hl" + i); if (!svg) return;
    $$("circle", svg).forEach((c) => { c.setAttribute("fill", L.deleted.includes(+c.dataset.slot) ? C.err : "#fff"); c.setAttribute("r", L.layer === 0 ? 4 : 5); });
    $(".pathlines", svg).innerHTML = "";
    p.visited.forEach(([slot, d], k) => steps.push({ svg, slot, k, layer: L.layer, final: false }));
    steps.push({ svg, slot: p.to, layer: L.layer, final: true, from: p.from });
  });
  const finals = new Set((hData.hits || []).map((h) => h.slot));
  let idx = 0;
  const per = Math.max(2, Math.floor(1600 / Math.max(1, steps.length)));
  const tick = () => {
    for (let n = 0; n < 6 && idx < steps.length; n++, idx++) {
      const s = steps[idx];
      const c = $(`circle[data-slot="${s.slot}"]`, s.svg); if (!c) continue;
      if (s.final) { c.setAttribute("fill", C.s1); c.setAttribute("r", 8); }
      else if (c.getAttribute("fill") === "#fff") c.setAttribute("fill", C.violet);
      if (s.layer === 0 && finals.has(s.slot)) { c.setAttribute("fill", C.s1); c.setAttribute("r", 7); }
    }
    if (idx < steps.length) hTimer = setTimeout(tick, per);
  };
  tick();
}

// ------------------------------------------------------------------ 6 storage
$("#stRefresh").addEventListener("click", loadStorage);
async function loadStorage() {
  try {
    const j = await api("/api/wal?n=30");
    const s = j.stats;
    $("#stStats").innerHTML = [
      statTile("live vectors", fmt(s.live)), statTile("tombstones", fmt(s.tombstones), s.slots ? (100 * s.tombstones / s.slots).toFixed(2) + "% of slots (auto-compacts at 25%)" : ""),
      statTile("WAL size", fmt(s.wal_bytes) + " B", `LSN ${fmt(s.snapshot_lsn)} → ${fmt(s.wal_last_lsn)}`),
      statTile("matrix capacity", fmt(s.capacity), `${fmt(s.slots)} rows used; doubles when full`),
    ].join("") + `<div style="grid-column:1/-1"><div class="label">snapshot files</div><p class="mono small">${Object.entries(j.snapshot_files).map(([f, b]) => `${esc(f)} ${(b / 1e6).toFixed(1)} MB`).join(" · ")}</p></div>`;
    const rows = j.tail.map((r) => r.status ? `<tr><td colspan="4"><span class="pill err">${esc(r.status)} record</span></td></tr>` :
      `<tr><td class="num">${r.lsn}</td><td><span class="pill ${r.op === "delete" ? "err" : "lav"}">${esc(r.op)}</span></td><td class="mono">${esc(r.id)}</td><td class="small">${esc(r.vector || "")}${r.document ? "<br>" + esc(r.document) : ""}</td></tr>`).join("");
    $("#stWal").innerHTML = j.tail.length ? `<table class="t"><tr><th>LSN</th><th>op</th><th>id</th><th>payload</th></tr>${rows}</table>`
      : `<div class="explain">The WAL is empty: everything is in the snapshot. Insert or delete something in tab 4 and refresh — each change appears here <i>before</i> it touches memory.</div>`;
  } catch (e) { errBox($("#stWal"), e); }
}
async function stAction(path, label) {
  const out = $("#stOut"); out.innerHTML = `<span class="spinner"></span> ${label}…`;
  try { const j = await api(path, {}); out.innerHTML = renderTrace(j.trace, label); loadStorage(); loadOverview(); } catch (e) { errBox(out, e); }
}
$("#stCkpt").addEventListener("click", () => stAction("/api/checkpoint", "checkpoint"));
$("#stReopen").addEventListener("click", () => stAction("/api/reopen", "restart (snapshot load + WAL replay)"));
$("#stCompact").addEventListener("click", () => { if (confirm("Compaction rebuilds the whole HNSW graph — several minutes for the full dataset. Continue?")) stAction("/api/compact", "compaction"); });

// ------------------------------------------------------------------ 7 bench
$("#bGo").addEventListener("click", async () => {
  busy($("#bBusy"), true);
  try {
    const j = await api("/api/bench", { queries: +$("#bN").value, k: 10 });
    const rows = j.rows;
    $("#bTable").innerHTML = `<table class="t"><tr><th>index</th><th>setting</th><th>recall@${j.k}</th><th>ms / query</th><th>p95 ms</th><th>distance calcs</th></tr>` +
      rows.map((r) => `<tr><td>${r.index}</td><td class="mono">${r.param ? r.param + "=" + r.value : "exact"}</td><td class="num">${(r.recall * 100).toFixed(1)}%</td>
        <td class="num">${r.latency_ms_mean.toFixed(2)}</td><td class="num">${r.latency_ms_p95.toFixed(2)}</td><td class="num">${fmt(r.distance_computations)}</td></tr>`).join("") +
      `</table><p class="small muted mt">${fmt(j.n)} vectors, ${j.queries} queries. IVF: ${j.ivf.nlist} clusters${j.ivf_build_s ? `, built in ${j.ivf_build_s}s` : ""}.
       Note: pure-Python HNSW pays interpreter overhead per hop, so on ~60k vectors numpy's single big matrix multiply (flat) can be competitive in <i>milliseconds</i> —
       compare the <b>distance calcs</b> column for the algorithmic difference, which is what dominates at millions of vectors.</p>`;
    // chart: x = distance computations (log), y = recall
    const W = 560, H = 380, P = 50;
    const xs = rows.map((r) => Math.log10(Math.max(1, r.distance_computations)));
    const x0 = Math.min(...xs) - 0.1, x1 = Math.max(...xs) + 0.1;
    const y0 = Math.max(0, Math.min(...rows.map((r) => r.recall)) - 0.05);
    const X = (v) => P + ((v - x0) / (x1 - x0)) * (W - P - 20), Y = (v) => H - P - ((v - y0) / (1.0 - y0 + 0.01)) * (H - P - 20);
    let s = `<svg class="viz" viewBox="0 0 ${W} ${H}"><line x1="${P}" y1="${H - P}" x2="${W - 10}" y2="${H - P}" stroke="${C.ink}" stroke-width="2"/><line x1="${P}" y1="10" x2="${P}" y2="${H - P}" stroke="${C.ink}" stroke-width="2"/>`;
    s += `<text x="${W / 2}" y="${H - 12}" text-anchor="middle" font-size="12">distance computations per query (log scale) →</text>`;
    s += `<text x="14" y="${H / 2}" font-size="12" transform="rotate(-90 14 ${H / 2})" text-anchor="middle">recall@${j.k} →</text>`;
    for (let v = Math.ceil(x0); v <= x1; v++) s += `<text x="${X(v)}" y="${H - P + 16}" text-anchor="middle" font-size="11">${fmt(10 ** v)}</text>`;
    for (const v of [y0, (y0 + 1) / 2, 1]) s += `<text x="${P - 6}" y="${Y(v) + 4}" text-anchor="end" font-size="11">${(v * 100).toFixed(0)}%</text><line x1="${P}" x2="${W - 10}" y1="${Y(v)}" y2="${Y(v)}" stroke="${C.dis}"/>`;
    for (const [name, col] of [["hnsw", C.s1], ["ivf", C.s2], ["flat", C.s3]]) {
      const rs = rows.filter((r) => r.index === name);
      if (rs.length > 1) s += `<polyline fill="none" stroke="${col}" stroke-width="2.5" points="${rs.map((r) => `${X(Math.log10(Math.max(1, r.distance_computations)))},${Y(r.recall)}`).join(" ")}"/>`;
      rs.forEach((r) => s += `<circle cx="${X(Math.log10(Math.max(1, r.distance_computations)))}" cy="${Y(r.recall)}" r="6" fill="${col}" stroke="${C.ink}" stroke-width="1.5"><title>${name} ${r.param || ""}=${r.value ?? ""}: recall ${(r.recall * 100).toFixed(1)}%, ${r.latency_ms_mean.toFixed(2)} ms</title></circle>`);
    }
    $("#bChart").innerHTML = s + "</svg>";
  } catch (e) { errBox($("#bTable"), e); }
  busy($("#bBusy"), false);
});

// ------------------------------------------------------------------ boot
loadOverview();
const initial = location.hash.slice(1);
if (initial && $("#tab-" + initial)) showTab(initial);
