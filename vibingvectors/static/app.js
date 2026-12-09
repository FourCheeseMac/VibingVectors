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
  if (name === "clusters") clInit();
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

// one color per source (the brand's chart series, in order, then faint grey)
const SRC = {
  recalls: { c: "#7E5BD6", label: "recall" }, complaints: { c: "#E0A800", label: "complaint" },
  investigations: { c: "#2E8B57", label: "investigation" }, bulletins: { c: "#2F6FC9", label: "bulletin" },
  ratings: { c: "#8A8A8A", label: "crash rating" },
};
const srcBadge = (s) => { const x = SRC[s] || { c: "#8A8A8A", label: s }; return `<span class="srcb" style="--c:${x.c}">${esc(x.label)}</span>`; };
const ymd = (d) => d ? `${String(d).slice(0, 4)}-${String(d).slice(4, 6)}-${String(d).slice(6, 8)}` : "";

function metaChips(m) {
  const out = [];
  if (m.crash) out.push('<span class="pill warn">CRASH</span>');
  if (m.fire) out.push('<span class="pill err">FIRE</span>');
  if (m.injured) out.push(`<span class="chip">${m.injured} injured</span>`);
  if (m.deaths) out.push(`<span class="pill err">${m.deaths} killed</span>`);
  if (m.investigation_type) out.push(`<span class="chip">${esc(m.investigation_type)} · ${m.open ? "open" : "closed"}</span>`);
  if (m.recall_campno) out.push(`<span class="chip">→ recall ${esc(m.recall_campno)}</span>`);
  if (m.comm_type) out.push(`<span class="chip">${esc(m.comm_type)}</span>`);
  if (m.stars_overall) out.push(`<span class="chip">${"★".repeat(m.stars_overall)}${"☆".repeat(5 - m.stars_overall)} overall</span>`);
  if (m.source && m.source !== "recalls" && m.report_date) out.push(`<span class="chip">${ymd(m.report_date)}</span>`);
  if (m.do_not_drive) out.push('<span class="pill err">DO NOT DRIVE</span>');
  if (m.park_outside) out.push('<span class="pill warn">PARK OUTSIDE</span>');
  if (m.chunk_type && (!m.source || m.source === "recalls")) out.push(`<span class="chip">${esc(m.chunk_type)}</span>`);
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
    if (h.similarity != null && opts.merged && !h.vector_rank) ranks.push(`<span class="pill" title="cosine to the question: the common scale used to merge collections">cos ${h.similarity.toFixed(3)}</span>`);
    const inExact = opts.exact ? (opts.exact.includes(h.id) ? '<span class="pill ok" title="also in the exact top-k">✓ exact</span>' : '<span class="pill warn" title="not in the exact top-k — an approximation miss">≈ approx</span>') : "";
    const doc = (h.document || "").split("\n");
    return `<div class="hit"><div class="head"><span class="label">${opts.cite ? "[" + (i + 1) + "]" : "#" + (i + 1)}</span>${srcBadge(h.metadata?.source || h.source || "recalls")}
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
    const r = j.record, rc = j.recall, src = j.source || "recalls";
    let html = `<div class="row"><h3 class="grow" style="margin:0">${srcBadge(src)} ${esc(r.id)}</h3><button class="btn" onclick="document.getElementById('modal').classList.remove('open')">Close</button></div>
      <p class="small muted">Stored in slot ${r.slot} of the <b>${esc(src)}</b> collection. This is one <b>chunk</b>${src === "recalls" ? "; below is the full recall it came from" : ""}.</p>
      <pre class="box">${esc(r.document)}</pre>`;
    if (src !== "recalls") {
      const skip = new Set(["models", "source", "part", "parts", "chunk_type", "doc_id"]);
      const rows = Object.entries(r.metadata).filter(([k, v]) => !skip.has(k) && v != null && v !== "" && !(Array.isArray(v) && !v.length) && v !== false);
      html += `<h3 class="mt">Metadata (what filters can use)</h3><div class="kv">${rows.map(([k, v]) => `<span>${esc(k)}</span><span class="small">${esc(Array.isArray(v) ? v.slice(0, 12).join(", ") : String(v))}</span>`).join("")}</div>`;
      if (rc) html += `<p class="small mt"><b>This investigation led to a recall</b>, which is in the recalls collection:</p>`;
    }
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
  const total = (j.collections || []).reduce((n, c) => n + c.live, 0) || s.live;
  $("#statusPills").innerHTML = `<span class="pill lav" title="${(j.collections || []).map((c) => c.name + ": " + fmt(c.live)).join(" · ")}">${fmt(total)} vectors · ${(j.collections || []).length || 1} sources</span><span class="pill">${s.dim}-d · ${esc(s.metric)}</span>
    <span class="pill">${esc(s.embedder || "")}</span>${j.llm && j.llm.base_url ? `<span class="pill ok" title="${esc(j.llm.source)}">LLM: ${esc(j.llm.label)} · ${esc(j.llm.model || "first available")}</span>`
      : `<span class="pill off" title="${esc(j.llm?.source || "")}. Set one up in the Ask tab → Model settings">LLM: offline mode</span>`}`;
  LLM.cfg = j.llm; llmPill();
  $("#ovStats").innerHTML = [
    statTile("chunks (live vectors)", fmt(s.live), `${fmt(s.tombstones)} tombstoned · ${fmt(s.slots)} slots used`),
    statTile("vector memory", s.vector_mb + " MB", `${fmt(s.live)} × ${s.dim} × 4 bytes (float32)`),
    statTile("HNSW layers", h ? h.layer_sizes.length : "—", h ? "nodes per layer: " + h.layer_sizes.map(fmt).join(" → ") : ""),
    statTile("avg links (layer 0)", h ? h.avg_degree_layer0 : "—", h ? `M=${h.M}, max ${h.M * 2} on layer 0` : ""),
    statTile("keyword vocabulary", fmt(s.bm25.vocabulary), `distinct words in the BM25 inverted index`),
    statTile("WAL since snapshot", fmt(s.wal_bytes) + " B", `last LSN ${fmt(s.wal_last_lsn)}, snapshot covers ≤ ${fmt(s.snapshot_lsn)}`),
  ].join("");
  $("#ovOpenTrace").innerHTML = renderTrace(j.open_trace, "open collection");
  SOURCES = j.collections || [];
  $("#ovSources").innerHTML = SOURCES.map((c) => `<div class="srcrow">${srcBadge(c.name)}<div class="grow"><div><b>${esc(c.name)}</b>
      <span class="mono small">${fmt(c.live)} chunks${c.records ? " · " + fmt(c.records) + " records" : ""} · ${esc(c.index)}${c.since ? " · " + c.since + "+" : ""}</span></div>
      <div class="small muted">${esc(c.describe)}</div></div></div>`).join("") +
    (SOURCES.length < 5 ? `<p class="small faint mt">Missing some? <code>python -m vibingvectors ingest</code> loads every dataset found in <code>data/</code>.</p>` : "");
  const sel = $("#sSource"), keep = sel.value;
  sel.innerHTML = SOURCES.map((c) => `<option value="${esc(c.name)}">${esc(c.name)} (${fmt(c.live)})</option>`).join("") +
    (SOURCES.length > 1 ? `<option value="all">all sources (federated)</option>` : "");
  if ([...sel.options].some((o) => o.value === keep)) sel.value = keep;
  if (!$("#aSources").dataset.ready) {
    $("#aSources").innerHTML = SOURCES.map((c) => `<button class="chip click on" data-src="${esc(c.name)}">${srcBadge(c.name)}</button>`).join("");
    $("#aSources").dataset.ready = 1;
  }
  const max = j.top_makes[0]?.[1] || 1;
  $("#ovMakes").innerHTML = j.top_makes.slice(0, 15).map(([m, n]) => `<div class="row" style="gap:8px;margin:3px 0">
    <span class="mono small" style="width:150px">${esc(m)}</span><span style="flex:1;height:14px;border:1.5px solid ${C.ink};background:${C.page};position:relative">
    <i style="position:absolute;inset:0 auto 0 0;width:${(n / max) * 100}%;background:${C.s1}"></i></span><span class="mono small" style="width:60px;text-align:right">${fmt(n)}</span></div>`).join("") +
    `<p class="small faint mt">Counts are chunks whose recall lists that make (≈2 chunks per recall).</p>`;
  $("#aSamples").innerHTML = j.samples.map((q) => `<span class="chip click" data-q="${esc(q)}">${esc(q)}</span>`).join("");
}
$("#aSamples").addEventListener("click", (e) => { const c = e.target.closest("[data-q]"); if (c) { $("#aQ").value = c.dataset.q; runAsk(); } });

let SOURCES = [];
$("#aSources").addEventListener("click", (e) => { const b = e.target.closest("[data-src]"); if (b) b.classList.toggle("on"); });
$("#sSource").addEventListener("change", () => { $("#sMix").style.display = $("#sSource").value === "all" ? "" : "none"; });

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
  const body = { query: $("#sQ").value, source: $("#sSource").value, mix: segVal("sMix"), k: +$("#sK").value, mode: segVal("sMode"), index: segVal("sIndex"), where,
    auto_filter: $("#sAuto").checked, ef_search: +$("#sEf").value, nprobe: +$("#sNp").value };
  $("#sInfo").innerHTML = '<span class="spinner"></span>';
  try {
    const j = await api("/api/search", body);
    const comps = j.trace.extra?.distance_computations;
    const total = j.trace.steps.find((s) => s.phase === "filter")?.data?.total;
    let info = `<div class="row mb">
      <span class="pill">${esc(body.source)}</span><span class="pill">${body.mode} · ${body.mode === "keyword" ? "BM25" : (j.index_used || body.index)}</span>
      ${j.index_used && body.mode !== "keyword" && j.index_used !== body.index ? `<span class="pill warn" title="building a pure-Python HNSW over this many vectors on demand would take many minutes">${esc(body.source)} has no ${esc(body.index)} index → used ${esc(j.index_used)}</span>` : ""}
      <span class="pill">embed ${j.embed_ms.toFixed(0)} ms</span><span class="pill">search ${j.trace.elapsed_ms.toFixed(1)} ms</span>
      ${comps ? `<span class="pill lav">${fmt(comps)} distance calcs of ${fmt(total)} vectors</span>` : ""}
      ${j.recall_vs_exact != null ? `<span class="pill ${j.recall_vs_exact >= 0.999 ? "ok" : "warn"}">recall vs exact: ${Math.round(j.recall_vs_exact * 100)}%</span>` : ""}</div>`;
    if (j.where) info += `<div class="explain mb small"><b>Filter applied:</b> <code>${esc(JSON.stringify(j.where))}</code>${j.analysis ? ` — pulled from your query: ${esc(JSON.stringify(j.analysis))}` : ""}</div>`;
    if (j.per_source) info += `<div class="explain mb small"><b>Federated search:</b> each collection searched on its own, then merged
      (${esc(j.mix)}) on one common scale, cosine similarity, which is comparable because every collection uses the same embedding model.<div class="mt">${j.per_source.map((p) =>
        `${srcBadge(p.source)} <span class="mono small">${p.hits} hits · best cos ${p.best != null ? p.best.toFixed(3) : "—"}</span>`).join(" &nbsp; ")}</div></div>`;
    $("#sInfo").innerHTML = info;
    $("#sHits").innerHTML = renderHits(j.hits, { exact: body.mode === "vector" && !j.per_source ? j.exact_ids : null, merged: !!j.per_source });
    $("#sMap").innerHTML = body.mode === "keyword" ? '<p class="small muted">Keyword search has no vectors to draw — BM25 scores words, not positions.</p>'
      : !j.map ? '<p class="small muted">No map in federated mode: the points come from different collections. Pick one collection to see its neighbourhood.</p>' : scatter(j.map);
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
  const out = $("#aOut"), offline = segVal("aLLM") === "offline";
  out.innerHTML = '<div class="card"><span class="spinner"></span> retrieving…</div>';
  const srcs = $$("#aSources [data-src].on").map((b) => b.dataset.src);
  const body = { question: $("#aQ").value, k: +$("#aK").value, mode: segVal("aMode"), llm: segVal("aLLM"), auto_filter: $("#aAuto").checked,
    sources: srcs.length ? srcs : null, mix: segVal("aMix") };
  let j = null, text = "";
  try {
    const r = await fetch("/api/ask/stream", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    if (!r.ok) { const e = await r.json().catch(() => ({})); throw new Error(typeof e.detail === "string" ? e.detail : JSON.stringify(e.detail || r.statusText)); }
    // Server-Sent Events over fetch: "event: <name>\ndata: <json>\n\n", read chunk by chunk as they arrive.
    const reader = r.body.getReader(), dec = new TextDecoder();
    let buf = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      let cut;
      while ((cut = buf.indexOf("\n\n")) >= 0) {
        const raw = buf.slice(0, cut); buf = buf.slice(cut + 2);
        const ev = (raw.match(/^event: (.*)$/m) || [])[1], data = JSON.parse((raw.match(/^data: (.*)$/m) || [, "null"])[1]);
        if (ev === "prepared") { j = data; out.innerHTML = askStages(j) + askStage5(j, offline); }
        else if (ev === "token") {
          text += data.t;
          const a = $("#aAnswer");
          // local "thinking" models stream <think>…</think> first: hide it live (it moves to a details box at the end)
          const visible = text.replace(/<think>[\s\S]*?(<\/think>\s*|$)/g, "");
          if (a) a.textContent = visible || (text.includes("<think>") ? "thinking…" : "");
        }
        else if (ev === "done") { $("#aStage5").outerHTML = askStage5({ ...j, ...data }, offline, true); }
        else if (ev === "error") throw new Error(data.message);
      }
    }
  } catch (e) { if (j) $("#aStage5").insertAdjacentHTML("afterbegin", `<div class="errbox">${esc(e.message)}</div>`); else errBox(out, e); }
}

function askStages(j) {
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
    `${j.per_source && j.per_source.length > 1 ? `<div class="mb">${j.per_source.map((p) => `${srcBadge(p.source)} <span class="mono small">${p.hits} · cos ${p.best != null ? p.best.toFixed(3) : "—"}${p.filter_label !== "no filter" ? " · " + esc(p.filter_label) : ""}</span>`).join(" &nbsp; ")}</div>` : ""}
     <details><summary>search trace</summary>${renderTrace(j.trace, "retrieval")}</details><div class="mt">${renderHits(j.hits, { cite: true, merged: j.per_source && j.per_source.length > 1 })}</div>`,
    j.per_source && j.per_source.length > 1
      ? `Each of ${j.per_source.length} collections was searched (${esc(segVal("aMode"))}, best chunk per document); ${j.hits_before_dedupe} chunks came back. They're merged ${j.mix === "balanced" ? "by taking turns (best source first, skipping anything far less similar than the top hit)" : "by cosine similarity alone"} into ${j.hits.length} passages. (${t.search_ms.toFixed(0)} ms)`
      : `${j.hits_before_dedupe} chunks came back from ${esc(segVal("aMode"))} search; keeping the best chunk per document leaves ${j.hits.length} passages. (${t.search_ms.toFixed(0)} ms)`);
  html += stage(4, "Build the prompt",
    `<details><summary>system prompt</summary><pre class="box">${esc(j.prompt.system)}</pre></details>
     <details open><summary>user message (sources + question)</summary><pre class="box">${esc(j.prompt.user)}</pre></details>`,
    `≈${fmt(j.prompt.approx_tokens)} tokens. The model only sees what's in here — that's the whole trick.`);
  return html;
}

function askStage5(j, offline, done = false) {
  const live = j.llm && !offline;
  let inner;
  if (!done) {
    inner = live ? `<div class="row small muted mb"><span class="spinner"></span> sending the prompt to <b>${esc(j.llm.label)}</b> · ${esc(j.llm.model || "first available model")}
        → <code>POST ${esc(j.llm.base_url)}${j.llm.protocol === "anthropic" ? "/messages" : "/chat/completions"}</code></div><div class="answer" id="aAnswer"></div>`
      : '<div class="row small muted"><span class="spinner"></span> building the extractive answer…</div>';
  } else {
    const t = j.timings;
    const ansHtml = esc(j.answer).replace(/\[(\d+)\]/g, (m, n) => { const h = j.hits[+n - 1]; return h ? `<span class="cite" data-rec="${esc(h.id)}" title="${esc(h.id)}">${n}</span>` : m; });
    inner = `${j.error ? `<div class="warnbox mb">${esc(j.error)}</div>` : ""}
      ${j.thinking ? `<details class="mb"><summary>model's reasoning (${fmt(j.thinking.length)} chars, not shown to users)</summary><pre class="box">${esc(j.thinking)}</pre></details>` : ""}
      <div class="answer">${ansHtml}</div>
      <div class="row mt"><span class="pill lav">${esc(j.model)}</span>${j.protocol ? `<span class="pill">${esc(j.protocol === "anthropic" ? "/messages" : "/chat/completions")}</span>` : ""}
        ${j.usage && j.usage.output_tokens != null ? `<span class="pill">${fmt(j.usage.input_tokens)} in / ${fmt(j.usage.output_tokens)} out tokens</span>` : ""}
        ${j.ttft_ms ? `<span class="pill">first token ${fmt(Math.round(j.ttft_ms))} ms</span>` : ""}<span class="pill">${fmt(Math.round(t.generate_ms))} ms total</span>
        ${j.stop_reason ? `<span class="pill">stop: ${esc(j.stop_reason)}</span>` : ""}</div>`;
  }
  const sub = !live ? `No model in use, so this is an extractive answer: the top passages verbatim. Open <b>Model settings</b> above to point at any chat endpoint (a local Ollama or LM Studio works).`
    : "The model writes from the sources only and cites them; tokens stream in as they are generated. Click a citation to open the source.";
  return `<div id="aStage5">${stage(5, "Generate the answer", inner, sub)}</div>`;
}

// ------------------------------------------------------------------ model settings (any chat endpoint)
const LLM = { presets: {}, cfg: null, provider: "custom" };

async function llmLoad() {
  try {
    const j = await api("/api/llm");
    LLM.presets = j.presets; LLM.cfg = j.config;
    $("#llmPresets").innerHTML = Object.entries(j.presets).map(([k, p]) => `<button class="chip click" data-p="${k}">${esc(p.label)}${p.key_set ? " ✓" : ""}</button>`).join("");
    $("#llmDetected").innerHTML = j.detected.length
      ? "Running on this computer: " + j.detected.map((d) => `<button class="chip click" data-p="${d.provider}">✓ ${esc(d.label)} · ${d.models.length} models</button>`).join("")
      : "No local server found on the usual ports (Ollama 11434, LM Studio 1234, llama.cpp 8080, vLLM 8001).";
    llmFill(j.config.base_url ? j.config : { provider: j.detected[0]?.provider || "ollama" });
    llmPill();
  } catch (e) { errBox($("#llmStatus"), e); }
}

function llmFill(c) {
  const p = LLM.presets[c.provider] || {};
  LLM.provider = c.provider || "custom";
  $$("#llmPresets .chip").forEach((b) => b.classList.toggle("on", b.dataset.p === LLM.provider));
  $$("#llmProto button").forEach((b) => b.classList.toggle("on", b.dataset.v === (c.protocol || p.protocol || "openai")));
  $("#llmBase").value = c.base_url ?? p.base_url ?? "";
  $("#llmModel").value = c.model ?? p.model ?? "";
  $("#llmTemp").value = c.temperature ?? ""; $("#llmMax").value = c.max_tokens ?? "";
  $("#llmKey").value = "";
  $("#llmKey").placeholder = p.key_env ? `blank = use $${p.key_env}${p.key_set ? " (set ✓)" : " (not set)"}` : c.has_key ? "a key is set for this endpoint" : "none needed for local servers";
  $("#llmNote").textContent = p.note || "";
  llmPreview();
}

function llmForm() {
  const num = (v) => (v === "" ? null : +v);
  return { provider: LLM.provider, protocol: segVal("llmProto"), base_url: $("#llmBase").value.trim(), model: $("#llmModel").value.trim(),
    api_key: $("#llmKey").value.trim() || null, temperature: num($("#llmTemp").value), max_tokens: num($("#llmMax").value) };
}

// Show the exact HTTP request this configuration produces: the whole difference between the two protocols.
function llmPreview() {
  const f = llmForm(), anth = f.protocol === "anthropic", base = f.base_url || "<base_url>";
  const headers = anth ? { "x-api-key": "<key>", "anthropic-version": "2023-06-01" } : { Authorization: "Bearer <key, if any>" };
  const msgs = anth ? { system: "<system prompt>", messages: [{ role: "user", content: "<sources + question>" }] }
    : { messages: [{ role: "system", content: "<system prompt>" }, { role: "user", content: "<sources + question>" }] };
  const bodyObj = { model: f.model || "<first model the server lists>", ...msgs, stream: true };
  if (anth || f.max_tokens) bodyObj.max_tokens = f.max_tokens || 2000;
  if (f.temperature != null) bodyObj.temperature = f.temperature;
  $("#llmPreview").textContent = `POST ${base}${anth ? "/messages" : "/chat/completions"}\n` +
    Object.entries(headers).map(([k, v]) => `${k}: ${v}`).join("\n") + "\n\n" + JSON.stringify(bodyObj, null, 2) +
    `\n\n← streamed back as Server-Sent Events; each token arrives in ${anth ? "content_block_delta → delta.text" : "choices[0].delta.content"}`;
}

function llmPill() {
  const c = LLM.cfg;
  $("#aModelPill").innerHTML = c && c.base_url ? `<span class="pill ok" title="${esc(c.source)}">model: ${esc(c.label)} · ${esc(c.model || "first available")}</span>`
    : `<span class="pill off" title="${esc(c?.source || "")}">model: none (offline)</span>`;
}

$("#llmToggle")?.addEventListener("click", () => {
  const card = $("#llmCard"), open = card.style.display === "none";
  card.style.display = open ? "" : "none";
  if (open) llmLoad();
});
$("#llmPresets")?.addEventListener("click", (e) => { const b = e.target.closest("[data-p]"); if (b) llmFill({ provider: b.dataset.p }); });
$("#llmDetected")?.addEventListener("click", (e) => { const b = e.target.closest("[data-p]"); if (b) llmFill({ provider: b.dataset.p }); });
$("#llmProto")?.addEventListener("click", () => setTimeout(llmPreview));
for (const id of ["llmBase", "llmModel", "llmTemp", "llmMax"]) $("#" + id)?.addEventListener("input", llmPreview);
$("#llmTest")?.addEventListener("click", async () => {
  busy($("#llmStatus"), true);
  try {
    const j = await api("/api/llm/test", llmForm());
    if (!j.ok) { $("#llmStatus").innerHTML = `<div class="errbox">✗ ${esc(j.error)}</div>`; return; }
    $("#llmModelList").innerHTML = j.models.map((m) => `<option value="${esc(m)}">`).join("");
    if (!$("#llmModel").value && j.models.length) { $("#llmModel").value = j.models[0]; llmPreview(); }
    $("#llmStatus").innerHTML = `<div class="okbox">✓ connected: <code>GET ${esc(j.endpoint)}</code> listed ${fmt(j.models.length)} models in ${j.ms} ms.
      ${j.models.length ? "Pick one in the model box (it suggests them)." : ""}</div>`;
  } catch (e) { errBox($("#llmStatus"), e); }
});
$("#llmUse")?.addEventListener("click", async () => {
  try {
    const j = await api("/api/llm", llmForm());
    LLM.cfg = j.config; llmPill(); loadOverview();
    $("#llmStatus").innerHTML = `<div class="okbox">Using <b>${esc(j.config.label)}</b> · ${esc(j.config.model || "first available model")}.
      ${j.saved_to ? `Saved to <code>${esc(j.saved_to)}</code> (without the API key).` : ""}</div>`;
  } catch (e) { errBox($("#llmStatus"), e); }
});
$("#llmOff")?.addEventListener("click", async () => {
  try { const j = await api("/api/llm", { offline: true }); LLM.cfg = j.config; llmPill(); loadOverview();
    $("#llmStatus").innerHTML = '<div class="okbox">Offline mode: answers are extractive, no model is called.</div>'; } catch (e) { errBox($("#llmStatus"), e); }
});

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

// ------------------------------------------------------------------ 8 CLUSTERS (advanced)
// One canvas, ~30k dots. Dots are drawn as small glowing sprites with additive blending, so dense regions
// light up. A uniform grid over the [0,1]² map makes hover lookups fast.
const CL = {
  sum: null, pts: null, method: "hdbscan", colorBy: "cluster", sel: null, selPoint: -1, hover: -1,
  query: null, querySet: null, view: { s: 1, cx: 0.5, cy: 0.5 }, vis: null, counts: null,
  f: { y0: 0, y1: 9999, make: -1, comp: -1, prob: 0, noise: true, dnd: false, labels: true },
  sprites: new Map(), grid: null, ready: false, loading: false, dpr: 1,
};
const PLASMA = ["#3B2AC9", "#7B1FD6", "#B5258F", "#E5506A", "#FA8D3B", "#F9D423"];
const NOISE_C = "#4A4858";

function clHue(i) { return `hsl(${(i * 137.508 + 265) % 360} 88% 63%)`; }
function clRamp(t) {
  t = Math.min(1, Math.max(0, t)) * (PLASMA.length - 1);
  const i = Math.min(PLASMA.length - 2, Math.floor(t)), f = t - i;
  const a = PLASMA[i].match(/\w\w/g).map((h) => parseInt(h, 16)), b = PLASMA[i + 1].match(/\w\w/g).map((h) => parseInt(h, 16));
  return `rgb(${a.map((v, k) => Math.round(v + (b[k] - v) * f)).join(",")})`;
}
const clLabels = () => CL.pts[CL.method];
const clClusters = () => CL.sum[CL.method];
function clClusterColor(c) { return c < 0 ? NOISE_C : clHue(c); }
function clColorOf(i) {
  const P = CL.pts;
  switch (CL.colorBy) {
    case "comp": return P.comp[i] < 12 ? clHue(P.comp[i] * 3) : NOISE_C;
    case "year": return clRamp((P.year[i] - CL.yearMin) / Math.max(1, CL.yearMax - CL.yearMin));
    case "units": return clRamp(Math.log10(1 + P.units[i]) / 6.5);
    default: return clClusterColor(clLabels()[i]);
  }
}
function clSprite(color, r) {
  const key = color + "|" + r;
  let s = CL.sprites.get(key);
  if (!s) {
    s = document.createElement("canvas");
    const d = Math.ceil(r * 2 + 2); s.width = s.height = d;
    const g = s.getContext("2d"), grad = g.createRadialGradient(d / 2, d / 2, 0, d / 2, d / 2, r);
    grad.addColorStop(0, "#FFFFFF"); grad.addColorStop(0.18, color); grad.addColorStop(0.6, color); grad.addColorStop(1, "rgba(0,0,0,0)");
    g.fillStyle = grad; g.fillRect(0, 0, d, d);
    CL.sprites.set(key, s);
  }
  return s;
}

async function clInit() {
  if (CL.ready || CL.loading) { if (CL.ready) clResize(); return; }
  CL.loading = true;
  try {
    const s = await api("/api/clusters");
    if (!s.ready) { $("#clEmpty").style.display = ""; $("#clMain").style.display = "none"; CL.loading = false; return; }
    CL.sum = s;
    CL.pts = await api("/api/clusters/points");
    $("#clEmpty").style.display = "none"; $("#clMain").style.display = "";
    clSetup();
    CL.ready = true;
  } catch (e) { $("#clEmpty").style.display = ""; errBox($("#clBuildBusy"), e); }
  CL.loading = false;
}

function clSetup() {
  const P = CL.pts, S = CL.sum;
  const years = P.year.filter((y) => y > 0);
  CL.yearMin = Math.min(...years); CL.yearMax = Math.max(...years);
  for (const id of ["clY0", "clY1"]) { const el = $("#" + id); el.min = CL.yearMin; el.max = CL.yearMax; }
  $("#clY0").value = CL.yearMin; $("#clY1").value = CL.yearMax;
  CL.f.y0 = CL.yearMin; CL.f.y1 = CL.yearMax;
  const cnt = (arr, n) => { const c = new Array(n).fill(0); arr.forEach((v) => c[v]++); return c; };
  const mc = cnt(P.make, P.makes.length), cc = cnt(P.comp, P.comps.length);
  $("#clMake").innerHTML = `<option value="-1">all makes</option>` + P.makes.slice(0, 120).map((m, i) => `<option value="${i}">${esc(m)} (${fmt(mc[i])})</option>`).join("");
  $("#clComp").innerHTML = `<option value="-1">all components</option>` + P.comps.map((m, i) => `<option value="${i}">${esc(m)} (${fmt(cc[i])})</option>`).join("");
  $("#ckK").value = S.params.k; $("#ckMCS").value = S.params.min_cluster_size; $("#ckMS").value = S.params.min_samples; $("#ckRes").value = S.params.resolution;
  $("#clStale").innerHTML = S.stale ? `<span class="pill warn" title="The collection changed since this map was built">map is older than the DB · rebuild</span>`
    : `<span class="pill ok">built ${esc(S.source.created)}</span>`;
  $("#clTrace").innerHTML = renderTrace(S.trace, "analyze");
  // spatial grid for hover
  const G = 160, grid = Array.from({ length: G * G }, () => []);
  for (let i = 0; i < P.n; i++) {
    const gx = Math.min(G - 1, Math.max(0, Math.floor(P.x[i] * G))), gy = Math.min(G - 1, Math.max(0, Math.floor(P.y[i] * G)));
    grid[gy * G + gx].push(i);
  }
  CL.grid = { G, cells: grid };
  clMetrics();
  clFilter();
  clResize();
}

function clFilter() {
  const P = CL.pts, f = CL.f, lab = clLabels(), n = P.n;
  const vis = new Uint8Array(n), counts = new Map();
  let shown = 0;
  for (let i = 0; i < n; i++) {
    if (P.year[i] && (P.year[i] < f.y0 || P.year[i] > f.y1)) continue;
    if (f.make >= 0 && P.make[i] !== f.make) continue;
    if (f.comp >= 0 && P.comp[i] !== f.comp) continue;
    if (f.dnd && !P.dnd[i]) continue;
    if (lab[i] < 0 && !f.noise) continue;
    if (CL.method === "hdbscan" && f.prob > 0 && P.prob[i] < f.prob) continue;
    vis[i] = 1; shown++;
    counts.set(lab[i], (counts.get(lab[i]) || 0) + 1);
  }
  CL.vis = vis; CL.counts = counts; CL.shown = shown;
  $("#clYearLbl").textContent = `${f.y0}–${f.y1}`;
  $("#clProbWrap").style.display = CL.method === "hdbscan" ? "" : "none";
  clList(); clLegend(); clDraw();
}

function clList() {
  const q = $("#clFind").value.trim().toLowerCase();
  const items = clClusters().filter((c) => !q || c.name.toLowerCase().includes(q) || c.terms.some(([t]) => t.includes(q)) ||
    c.components.some(([k]) => k.toLowerCase().includes(q)));
  $("#clNClusters").textContent = `${clClusters().length} ${CL.method === "hdbscan" ? "clusters" : "communities"}`;
  $("#clList").innerHTML = items.map((c) => {
    const k = CL.counts.get(c.id) || 0;
    return `<div class="it ${CL.sel === c.id ? "on" : ""} ${k ? "" : "empty"}" data-c="${c.id}"><i class="sw" style="background:${clClusterColor(c.id)}"></i>
      <span>${esc(c.name)}</span><span class="n">${k === c.size ? fmt(c.size) : fmt(k) + "/" + fmt(c.size)}</span></div>`;
  }).join("") || '<div class="it">no match</div>';
}

function clLegend() {
  const P = CL.pts;
  let h = "";
  if (CL.colorBy === "comp") h = P.comps.slice(0, 12).map((c, i) => `<span style="--c:${clHue(i * 3)}">${esc(c)}</span>`).join("") + `<span style="--c:${NOISE_C}">other</span>`;
  else if (CL.colorBy === "year") h = `<span class="mono">${CL.yearMin}<i class="ramp" style="background:linear-gradient(90deg,${PLASMA.join(",")})"></i>${CL.yearMax}</span>`;
  else if (CL.colorBy === "units") h = `<span class="mono">1 vehicle<i class="ramp" style="background:linear-gradient(90deg,${PLASMA.join(",")})"></i>3M+ vehicles</span>`;
  else h = `<span class="mono">${CL.method === "hdbscan" ? "grey = noise (no dense crowd)" : "grey = tiny community"}</span>`;
  $("#clLegend").innerHTML = h;
}

function clResize() {
  const cv = $("#clCanvas"); if (!cv || !cv.offsetWidth) return;
  CL.dpr = window.devicePixelRatio || 1;
  cv.width = cv.offsetWidth * CL.dpr; cv.height = cv.offsetHeight * CL.dpr;
  clDraw();
}
window.addEventListener("resize", () => { if (CL.ready) clResize(); });

// world [0,1]² ↔ screen (CSS px). y is flipped so "up" is up.
function clScale() { const cv = $("#clCanvas"); return Math.min(cv.offsetWidth, cv.offsetHeight) * 0.92 * CL.view.s; }
function clToScreen(x, y) {
  const cv = $("#clCanvas"), k = clScale();
  return [cv.offsetWidth / 2 + (x - CL.view.cx) * k, cv.offsetHeight / 2 - (y - CL.view.cy) * k];
}
function clToWorld(sx, sy) {
  const cv = $("#clCanvas"), k = clScale();
  return [CL.view.cx + (sx - cv.offsetWidth / 2) / k, CL.view.cy - (sy - cv.offsetHeight / 2) / k];
}

function clDraw() {
  if (!CL.pts) return;
  const cv = $("#clCanvas"), g = cv.getContext("2d"), P = CL.pts, lab = clLabels();
  const W = cv.offsetWidth, H = cv.offsetHeight;
  g.setTransform(CL.dpr, 0, 0, CL.dpr, 0, 0);
  g.globalCompositeOperation = "source-over";
  g.fillStyle = "#17151F"; g.fillRect(0, 0, W, H);
  const r = Math.max(2.6, Math.min(7, 2.6 * Math.sqrt(CL.view.s)));
  const focus = CL.sel != null ? (i) => lab[i] === CL.sel : CL.querySet ? (i) => CL.querySet.has(i) : null;
  // pass 1: dimmed context; pass 2: highlighted points with additive glow
  const buckets = new Map(), dim = [];
  for (let i = 0; i < P.n; i++) {
    if (!CL.vis[i]) continue;
    const [sx, sy] = clToScreen(P.x[i], P.y[i]);
    if (sx < -6 || sy < -6 || sx > W + 6 || sy > H + 6) continue;
    if (focus && !focus(i)) { dim.push(sx, sy); continue; }
    const c = clColorOf(i);
    let b = buckets.get(c); if (!b) buckets.set(c, (b = [])); b.push(sx, sy);
  }
  g.fillStyle = "rgba(160,155,190,0.16)";
  for (let k = 0; k < dim.length; k += 2) g.fillRect(dim[k] - 0.8, dim[k + 1] - 0.8, 1.6, 1.6);
  g.globalCompositeOperation = "lighter";
  g.globalAlpha = focus ? 0.95 : 0.62;
  for (const [c, pts] of buckets) {
    const spr = clSprite(c === NOISE_C ? "rgba(110,106,130,0.55)" : c, r), o = spr.width / 2;
    for (let k = 0; k < pts.length; k += 2) g.drawImage(spr, pts[k] - o, pts[k + 1] - o);
  }
  g.globalAlpha = 1; g.globalCompositeOperation = "source-over";
  if (CL.sel != null) clHull(g, CL.sel);
  if (CL.query) clDrawQuery(g);
  if (CL.f.labels && CL.colorBy === "cluster") clDrawLabels(g, W, H);
  for (const [i, ring] of [[CL.selPoint, "#FFFFFF"], [CL.hover, "#FFC94D"]]) {
    if (i < 0 || !CL.pts) continue;
    const [sx, sy] = clToScreen(P.x[i], P.y[i]);
    g.strokeStyle = ring; g.lineWidth = 2; g.beginPath(); g.arc(sx, sy, r + 4, 0, 7); g.stroke();
  }
  $("#clCount").textContent = `${fmt(CL.shown)} of ${fmt(P.n)} recalls shown · zoom ${CL.view.s.toFixed(1)}×`;
}

function clHull(g, cid) {
  // Outline the cluster's core: drop stray members far from its centre (more than 2.5× the median distance),
  // or one outlier would stretch the outline across the whole map.
  const P = CL.pts, lab = clLabels(), c = clClusters()[cid], all = [];
  for (let i = 0; i < P.n; i++) if (lab[i] === cid && CL.vis[i]) all.push(i);
  const d = all.map((i) => Math.hypot(P.x[i] - c.xy[0], P.y[i] - c.xy[1]));
  const med = d.slice().sort((a, b) => a - b)[Math.floor(d.length / 2)] || 0;
  const pts = all.filter((_, k) => d[k] <= 2.5 * med + 1e-6).map((i) => clToScreen(P.x[i], P.y[i]));
  if (pts.length < 3) return;
  pts.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const cross = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
  const lower = [], upper = [];
  for (const p of pts) { while (lower.length >= 2 && cross(lower.at(-2), lower.at(-1), p) <= 0) lower.pop(); lower.push(p); }
  for (const p of pts.slice().reverse()) { while (upper.length >= 2 && cross(upper.at(-2), upper.at(-1), p) <= 0) upper.pop(); upper.push(p); }
  const hull = lower.slice(0, -1).concat(upper.slice(0, -1));
  g.beginPath(); hull.forEach(([x, y], k) => (k ? g.lineTo(x, y) : g.moveTo(x, y))); g.closePath();
  g.fillStyle = "rgba(255,255,255,0.05)"; g.fill();
  g.setLineDash([6, 4]); g.strokeStyle = clClusterColor(cid); g.lineWidth = 1.5; g.stroke(); g.setLineDash([]);
}

function clDrawLabels(g, W, H) {
  const placed = [];
  g.font = "600 11px 'IBM Plex Mono', monospace"; g.textBaseline = "middle";
  const cls = clClusters().slice().sort((a, b) => b.size - a.size);
  const minSize = CL.method === "hdbscan" ? 150 / CL.view.s ** 2 : 0;
  for (const c of cls) {
    if (!(CL.counts.get(c.id) > 0)) continue;
    if (CL.sel == null && c.size < minSize) continue;
    if (CL.sel != null && c.id !== CL.sel) continue;
    const [sx, sy] = clToScreen(c.xy[0], c.xy[1]);
    const text = c.name.length > 34 ? c.name.slice(0, 33) + "…" : c.name;
    const w = g.measureText(text).width + 14, h = 20, x = sx + 8, y = sy - h / 2;
    if (x < 0 || y < 0 || x + w > W || y + h > H) continue;
    if (placed.some((p) => x < p[0] + p[2] && x + w > p[0] && y < p[1] + p[3] && y + h > p[1])) continue;
    placed.push([x, y, w, h]); c._box = [x, y, w, h];
    g.fillStyle = clClusterColor(c.id); g.strokeStyle = "#121212"; g.lineWidth = 2;
    g.beginPath(); g.arc(sx, sy, 5, 0, 7); g.fill(); g.stroke();
    g.fillStyle = "#FFFFFF"; g.fillRect(x, y, w, h); g.strokeRect(x, y, w, h);
    g.fillStyle = "#121212"; g.fillText(text, x + 7, y + h / 2 + 1);
  }
  CL.labelBoxes = placed.length ? cls.filter((c) => c._box && placed.includes(c._box)) : [];
}

function clDrawQuery(g) {
  const q = CL.query, P = CL.pts, [qx, qy] = clToScreen(q.xy[0], q.xy[1]);
  g.strokeStyle = "rgba(255,255,255,0.55)"; g.lineWidth = 1;
  for (const nb of q.neighbors) { const [sx, sy] = clToScreen(P.x[nb.i], P.y[nb.i]); g.beginPath(); g.moveTo(qx, qy); g.lineTo(sx, sy); g.stroke(); }
  // a 5-point star
  g.beginPath();
  for (let k = 0; k < 10; k++) { const a = -Math.PI / 2 + (k * Math.PI) / 5, rr = k % 2 ? 6 : 14; g.lineTo(qx + rr * Math.cos(a), qy + rr * Math.sin(a)); }
  g.closePath(); g.fillStyle = "#FFC94D"; g.strokeStyle = "#121212"; g.lineWidth = 2; g.fill(); g.stroke();
}

function clNearest(sx, sy, maxPx = 8) {
  const P = CL.pts, [wx, wy] = clToWorld(sx, sy), G = CL.grid.G, cell = Math.max(1, Math.ceil((maxPx / clScale()) * G));
  const gx = Math.floor(wx * G), gy = Math.floor(wy * G);
  let best = -1, bd = maxPx * maxPx;
  for (let y = gy - cell; y <= gy + cell; y++) for (let x = gx - cell; x <= gx + cell; x++) {
    if (x < 0 || y < 0 || x >= G || y >= G) continue;
    for (const i of CL.grid.cells[y * G + x]) {
      if (!CL.vis[i]) continue;
      const [px, py] = clToScreen(P.x[i], P.y[i]), d = (px - sx) ** 2 + (py - sy) ** 2;
      if (d < bd) { bd = d; best = i; }
    }
  }
  return best;
}
function clClusterName(method, id) { const c = CL.sum[method][id]; return id < 0 ? (method === "hdbscan" ? "noise" : "tiny community") : c ? c.name : "?"; }

function clTip(i, sx, sy) {
  const tip = $("#clTip"), P = CL.pts;
  if (i < 0) { tip.style.display = "none"; return; }
  tip.innerHTML = `<div class="mono"><b>${esc(P.campno[i])}</b> · ${P.year[i] || "?"} · ${esc(P.makes[P.make[i]])}</div>
    <div class="small">${esc(P.comps[P.comp[i]])} · ${fmt(P.units[i])} units</div>
    <div class="small mt" style="margin-top:4px"><i class="sw" style="display:inline-block;width:10px;height:10px;border:1.5px solid #121212;background:${clClusterColor(P.hdbscan[i])}"></i>
      HDBSCAN: ${esc(clClusterName("hdbscan", P.hdbscan[i]))}${P.hdbscan[i] >= 0 ? ` (${Math.round(P.prob[i] * 100)}%)` : ""}<br>
      <i class="sw" style="display:inline-block;width:10px;height:10px;border:1.5px solid #121212;background:${clClusterColor(P.leiden[i])}"></i>
      Leiden: ${esc(clClusterName("leiden", P.leiden[i]))}</div>`;
  const card = $(".clmapcard");
  tip.style.display = "block";
  tip.style.left = Math.min(sx + 14, card.offsetWidth - tip.offsetWidth - 8) + "px";
  tip.style.top = Math.min(sy + 14, card.offsetHeight - tip.offsetHeight - 8) + "px";
}

// mouse: wheel zoom about the cursor, drag pan, click select, dblclick reset
(() => {
  const cv = $("#clCanvas"); if (!cv) return;
  let drag = null, moved = false;
  cv.addEventListener("wheel", (e) => {
    if (!CL.ready) return; e.preventDefault();
    const rect = cv.getBoundingClientRect(), sx = e.clientX - rect.left, sy = e.clientY - rect.top;
    const [wx, wy] = clToWorld(sx, sy);
    CL.view.s = Math.min(60, Math.max(0.6, CL.view.s * Math.exp(-e.deltaY * 0.0015)));
    const [nx, ny] = clToWorld(sx, sy);
    CL.view.cx += wx - nx; CL.view.cy += wy - ny;
    clDraw();
  }, { passive: false });
  cv.addEventListener("pointerdown", (e) => { drag = { x: e.clientX, y: e.clientY, cx: CL.view.cx, cy: CL.view.cy }; moved = false; cv.setPointerCapture(e.pointerId); });
  cv.addEventListener("pointermove", (e) => {
    if (!CL.ready) return;
    const rect = cv.getBoundingClientRect(), sx = e.clientX - rect.left, sy = e.clientY - rect.top;
    if (drag) {
      const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
      if (Math.abs(dx) + Math.abs(dy) > 3) { moved = true; cv.classList.add("drag"); }
      if (moved) { const k = clScale(); CL.view.cx = drag.cx - dx / k; CL.view.cy = drag.cy + dy / k; clTip(-1); clDraw(); return; }
    }
    const i = clNearest(sx, sy);
    if (i !== CL.hover) { CL.hover = i; clDraw(); }
    clTip(i, sx, sy);
  });
  cv.addEventListener("pointerup", (e) => {
    cv.classList.remove("drag");
    if (drag && !moved && CL.ready) {
      const rect = cv.getBoundingClientRect(), sx = e.clientX - rect.left, sy = e.clientY - rect.top;
      const box = (CL.labelBoxes || []).find((c) => sx >= c._box[0] && sx <= c._box[0] + c._box[2] && sy >= c._box[1] && sy <= c._box[1] + c._box[3]);
      if (box) clSelect(CL.sel === box.id ? null : box.id);
      else { const i = clNearest(sx, sy); if (i >= 0) clPoint(i); }
    }
    drag = null;
  });
  cv.addEventListener("pointerleave", () => { CL.hover = -1; clTip(-1); if (CL.ready) clDraw(); });
  cv.addEventListener("dblclick", () => { CL.view = { s: 1, cx: 0.5, cy: 0.5 }; clDraw(); });
})();

function clZoomTo(xy, s) { CL.view = { s: Math.max(CL.view.s, s), cx: xy[0], cy: xy[1] }; }

function clSelect(cid, zoom = true) {
  CL.sel = cid;
  if (cid != null) {
    const c = clClusters()[cid];
    if (zoom) clZoomTo(c.xy, 2.2);
    clDetailCluster(c);
  }
  clList(); clDraw();
}

function clDetailCluster(c) {
  const P = CL.pts, lab = clLabels(), other = CL.method === "hdbscan" ? "leiden" : "hdbscan";
  const yrs = new Map(); let n = 0;
  const otherCount = new Map();
  for (let i = 0; i < P.n; i++) if (lab[i] === c.id) {
    n++; if (P.year[i]) yrs.set(P.year[i], (yrs.get(P.year[i]) || 0) + 1);
    const o = P[other][i]; otherCount.set(o, (otherCount.get(o) || 0) + 1);
  }
  const ymax = Math.max(1, ...yrs.values());
  const hist = Array.from({ length: CL.yearMax - CL.yearMin + 1 }, (_, k) => {
    const y = CL.yearMin + k, v = yrs.get(y) || 0;
    return `<i style="height:${(v / ymax) * 100}%" title="${y}: ${v}"></i>`;
  }).join("");
  const tmax = Math.max(...c.terms.map((t) => t[1]), 1e-9);
  const best = [...otherCount.entries()].sort((a, b) => b[1] - a[1]).slice(0, 3);
  $("#clDetail").innerHTML = `<div class="row"><i class="sw" style="display:inline-block;width:18px;height:18px;border:2px solid #121212;background:${clClusterColor(c.id)}"></i>
      <span class="label grow">${CL.method === "hdbscan" ? "HDBSCAN cluster" : "Leiden community"} #${c.id}</span>
      <button class="btn" id="clUnsel" style="padding:6px 10px">✕ clear</button></div>
    <h3 class="mt">${esc(c.name)}</h3>
    <div class="kv mt"><span>size</span><span>${fmt(c.size)} recalls · ${fmt(c.units_affected)} vehicles affected${c.do_not_drive ? ` · <span class="pill err">${c.do_not_drive} do-not-drive</span>` : ""}</span>
      <span>cohesion</span><span>${c.cohesion.toFixed(3)} <span class="muted small">(length of the mean member vector: 1 = all identical)</span></span>
      ${c.mean_membership != null ? `<span>mean membership</span><span>${(c.mean_membership * 100).toFixed(0)}% <span class="muted small">(how firmly HDBSCAN holds its members)</span></span>` : ""}
      <span>years</span><span>${c.years ? `${c.years[0]}–${c.years[2]} (median ${c.years[1]})` : "—"}</span>
      <span>top components</span><span>${c.components.map(([k, v]) => `<span class="chip">${esc(k)} ${Math.round((v / c.size) * 100)}%</span>`).join("")}</span>
      <span>top makes</span><span>${c.makes.map(([k, v]) => `<span class="chip">${esc(k)} ${fmt(v)}</span>`).join("")}</span>
      <span>≈ in ${other}</span><span>${best.map(([o, v]) => `<span class="chip click" data-other="${o}">${esc(clClusterName(other, o))} ${Math.round((v / n) * 100)}%</span>`).join("")}</span>
    </div>
    <div class="label mt">why this name (c-TF-IDF)</div>
    ${c.terms.map(([t, s]) => `<div class="termbar"><span class="mono">${esc(t)}</span><div class="bar"><i style="width:${(s / tmax) * 100}%"></i></div></div>`).join("")}
    <div class="label mt">recalls per report year</div><div class="hist mt">${hist}</div>
    <div class="row small mono muted"><span class="grow">${CL.yearMin}</span><span>${CL.yearMax}</span></div>
    <div class="label mt">closest to the centroid</div>
    <div>${c.examples.map((id) => `<span class="chip click" data-camp="${esc(id)}">${esc(id)}${id === c.medoid ? " ★" : ""}</span>`).join("")}</div>
    <p class="small muted">★ = the medoid: the real recall nearest the centroid, the best single "typical example".</p>`;
  $("#clUnsel").onclick = () => clSelect(null);
  $$("#clDetail [data-camp]").forEach((el) => el.onclick = () => clPoint(CL.pts.campno.indexOf(el.dataset.camp)));
  $$("#clDetail [data-other]").forEach((el) => el.onclick = () => { clSetMethod(other); const o = +el.dataset.other; if (o >= 0) clSelect(o); });
}

async function clPoint(i) {
  if (i < 0) return;
  CL.selPoint = i; clDraw();
  try {
    const r = await api(`/api/clusters/point/${i}`);
    const d = String(r.report_date || "");
    $("#clDetail").innerHTML = `<div class="row"><span class="label grow">Recall</span><button class="btn" id="clUnsel" style="padding:6px 10px">✕ clear</button></div>
      <h3 class="mt mono">${esc(r.campno)}</h3>
      <div class="row">${r.do_not_drive ? '<span class="pill err">DO NOT DRIVE</span>' : ""}${r.park_outside ? '<span class="pill warn">PARK OUTSIDE</span>' : ""}
        <span class="chip">${d.slice(0, 4)}-${d.slice(4, 6)}-${d.slice(6, 8)}</span><span class="chip">${esc(r.manufacturer)}</span><span class="chip">${fmt(r.units_affected)} units</span></div>
      <p class="mt">${esc(r.text)}</p>
      ${r.remedy ? `<p class="small muted"><b>Remedy:</b> ${esc(r.remedy)}</p>` : ""}
      <div class="small">${r.vehicles.map((v) => `<span class="chip">${esc(v)}</span>`).join("")}${r.n_vehicles > r.vehicles.length ? ` <span class="muted">+${r.n_vehicles - r.vehicles.length} more</span>` : ""}</div>
      <div class="kv mt"><span>HDBSCAN</span><span><span class="chip click" data-m="hdbscan" data-c="${r.hdbscan}">${esc(clClusterName("hdbscan", r.hdbscan))}</span></span>
        <span>Leiden</span><span><span class="chip click" data-m="leiden" data-c="${r.leiden}">${esc(clClusterName("leiden", r.leiden))}</span></span></div>`;
    $("#clUnsel").onclick = () => { CL.selPoint = -1; clSelect(null); };
    $$("#clDetail [data-m]").forEach((el) => el.onclick = () => { const c = +el.dataset.c; if (c < 0) return; clSetMethod(el.dataset.m); clSelect(c); });
  } catch (e) { errBox($("#clDetail"), e); }
}

function clSetMethod(m) {
  if (CL.method === m) return;
  CL.method = m; CL.sel = null;
  $$("#clMethod button").forEach((b) => b.classList.toggle("on", b.dataset.v === m));
  clFilter();
  if (CL.query) clRenderRoute();
}

async function clLocate() {
  const q = $("#clQ").value.trim(); if (!q) return;
  busy($("#clQBusy"), true);
  try {
    const r = await api("/api/clusters/locate", { query: q });
    CL.query = r; CL.querySet = new Set(r.similar.slice(0, 300)); CL.sel = null;
    clZoomTo(r.xy, 2.5);
    clRenderRoute(); clList(); clDraw();
  } catch (e) { errBox($("#clRoute"), e); }
  busy($("#clQBusy"), false);
}

function clRenderRoute() {
  const r = CL.query; if (!r) return;
  const P = CL.pts, routes = r.routes[CL.method], best = routes[0];
  const nbLab = r.neighbors.map((nb) => P[CL.method][nb.i]);
  const agree = nbLab.filter((l) => l === best.id).length;
  $("#clRoute").innerHTML = `<div class="label">Where “${esc($("#clQ").value.trim())}” lands</div>
    <p class="small mt">Embedded and compared with all ${clClusters().length} ${CL.method} centroids in ${r.ms} ms. The nearest centroid is its cluster;
      that is the same move IVF makes to pick which lists to scan (step 7), just with centroids found by ${CL.method === "hdbscan" ? "density" : "graph communities"} instead of k-means.</p>
    ${routes.map((x) => `<div class="routebar" data-c="${x.id}"><span><i class="sw" style="display:inline-block;width:11px;height:11px;border:1.5px solid #121212;background:${clClusterColor(x.id)}"></i>
      ${esc(clClusterName(CL.method, x.id))}</span><div class="bar"><i style="width:${Math.max(0, x.similarity) * 100}%"></i></div><span class="mono small">${x.similarity.toFixed(3)}</span></div>`).join("")}
    <p class="small mt">Check: <b>${agree} of its ${r.neighbors.length}</b> nearest recalls are in that cluster. The star sits at the
      similarity-weighted average position of those ${r.neighbors.length} (lines); the 300 most similar recalls stay lit.</p>
    <div class="mt">${r.neighbors.slice(0, 6).map((nb) => `<span class="chip click" data-i="${nb.i}">${esc(nb.campno)} · ${nb.similarity.toFixed(2)}</span>`).join("")}</div>`;
  $$("#clRoute [data-c]").forEach((el) => el.onclick = () => clSelect(+el.dataset.c));
  $$("#clRoute [data-i]").forEach((el) => el.onclick = () => clPoint(+el.dataset.i));
}

function clMetrics() {
  const m = CL.sum.metrics, S = CL.sum;
  $("#clMetrics").innerHTML = `<div class="label">How good are these clusters?</div>
    <div class="metric"><span class="v">${m.hdbscan_vs_leiden.nmi.toFixed(2)}</span><span><b>NMI, HDBSCAN vs Leiden.</b> Knowing a recall's HDBSCAN cluster tells you this much (0–1) about its Leiden community.
      Two very different algorithms mostly agree, so the structure is real, not an artefact of one method.</span>
      <span class="v">${m.hdbscan_vs_leiden.ari.toFixed(2)}</span><span><b>ARI.</b> Pair-counting agreement. Lower than NMI because HDBSCAN cuts finer
        (${S.hdbscan.length} clusters vs ${S.leiden.length} communities): one Leiden community often holds several HDBSCAN clusters.</span>
      <span class="v">${m.leiden_modularity.toFixed(2)}</span><span><b>Leiden modularity.</b> Share of graph edges inside communities, minus what chance would give.
        Above ~0.3 is meaningful; ${m.leiden_modularity.toFixed(2)} is a very clean split.</span>
      <span class="v">${Math.round(m.hdbscan_noise_fraction * 100)}%</span><span><b>HDBSCAN noise.</b> Recalls in no dense crowd: one-off defects. HDBSCAN is allowed to say
        “doesn't belong anywhere”, which k-means and Leiden never do.</span>
      <span class="v">${m.hdbscan_vs_component.nmi.toFixed(2)}</span><span><b>NMI vs NHTSA's own component labels.</b> The clusters partly match the human taxonomy,
        but not fully: they also split by vehicle type (motorcycles, trailers, school buses), by era, and even by the manufacturer's writing style.</span>
    </div>`;
}

async function clRun(params, busyEl) {
  busy(busyEl, true);
  try {
    await api("/api/clusters/run", params);
    CL.ready = false; CL.sel = null; CL.selPoint = -1; CL.query = null; CL.querySet = null;
    await clInit();
  } catch (e) { errBox(busyEl, e); return; }
  busy(busyEl, false);
}

$("#clBuild")?.addEventListener("click", () => clRun({}, $("#clBuildBusy")));
$("#clRebuild")?.addEventListener("click", () => clRun({ k: +$("#ckK").value, min_cluster_size: +$("#ckMCS").value,
  min_samples: +$("#ckMS").value, resolution: +$("#ckRes").value }, $("#clRebuildBusy")));
$("#clMethod")?.addEventListener("click", (e) => { const b = e.target.closest("button"); if (b && CL.ready) clSetMethod(b.dataset.v); });
$("#clColor")?.addEventListener("click", (e) => { const b = e.target.closest("button"); if (b && CL.ready) { CL.colorBy = b.dataset.v; clLegend(); clDraw(); } });
$("#clList")?.addEventListener("click", (e) => { const it = e.target.closest("[data-c]"); if (it) { const c = +it.dataset.c; clSelect(CL.sel === c ? null : c); } });
$("#clFind")?.addEventListener("input", () => CL.ready && clList());
$("#clLocate")?.addEventListener("click", clLocate);
$("#clQ")?.addEventListener("keydown", (e) => { if (e.key === "Enter") clLocate(); });
$("#clClearQ")?.addEventListener("click", () => {
  CL.query = null; CL.querySet = null; $("#clQ").value = ""; CL.view = { s: 1, cx: 0.5, cy: 0.5 };
  $("#clRoute").innerHTML = `<div class="label">Where does a question land?</div><p class="muted small mt">Type a question above and press <b>Locate</b>.</p>`;
  clDraw();
});
for (const [id, key, conv] of [["clY0", "y0", Number], ["clY1", "y1", Number], ["clMake", "make", Number], ["clComp", "comp", Number], ["clProb", "prob", Number]]) {
  $("#" + id)?.addEventListener("input", (e) => {
    if (!CL.ready) return;
    CL.f[key] = conv(e.target.value);
    if (key === "y0" && CL.f.y0 > CL.f.y1) { CL.f.y1 = CL.f.y0; $("#clY1").value = CL.f.y1; }
    if (key === "y1" && CL.f.y1 < CL.f.y0) { CL.f.y0 = CL.f.y1; $("#clY0").value = CL.f.y0; }
    if (key === "prob") $("#clProbLbl").textContent = CL.f.prob.toFixed(2);
    clFilter();
  });
}
for (const [id, key] of [["clNoise", "noise"], ["clDnd", "dnd"], ["clLabels", "labels"]]) {
  $("#" + id)?.addEventListener("change", (e) => { if (!CL.ready) return; CL.f[key] = e.target.checked; clFilter(); });
}

// ------------------------------------------------------------------ boot
loadOverview();
const initial = location.hash.slice(1);
if (initial && $("#tab-" + initial)) showTab(initial);
