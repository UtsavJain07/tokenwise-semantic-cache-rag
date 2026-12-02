/* TokenWise — ask page. No dependencies. Streams POST /v1/query/stream (SSE over fetch). */
"use strict";

(() => {
  const MAX_CHARS = 500;
  const SUGGESTIONS = {
    Popular: [
      "What is a Pod?",
      "How do I create a PersistentVolumeClaim?",
      "What is the difference between a Deployment and a StatefulSet?",
      "How do I expose a Deployment with a Service?",
    ],
    "Try a paraphrase": [
      "How can I make a PVC?",
      "what's a pod in k8s",
      "Explain pods",
    ],
    Hard: [
      "Why would a StatefulSet pod stay Pending after draining a node?",
      "How do PodDisruptionBudgets interact with the cluster autoscaler during scale-down?",
      "Can an HPA scale on a custom metric while a VPA manages the same Deployment?",
    ],
  };
  const PATHS = {
    cache_exact: { label: "Exact cache hit", cls: "cache_exact", explain: "Same question (after normalization) was answered before — served from the L1 exact cache. No LLM call." },
    cache_semantic: { label: "Semantic cache hit", cls: "cache_semantic", explain: "A previous question with the same meaning matched in the L2 vector cache and passed the verifier. No LLM call." },
    small: { label: "Small model", cls: "small", explain: "Cache miss; the router judged the question easy enough for the small tier." },
    large: { label: "Large model", cls: "large", explain: "Cache miss; the router sent the question to a large tier." },
    llm_escalated: { label: "Escalated", cls: "llm_escalated", explain: "Cascade: the small model was not confident, so the question was escalated to the large model." },
    llm_fallback: { label: "Fallback", cls: "llm_fallback", explain: "The routed model was rate-limited, exhausted or unavailable — the failover chain answered." },
    error: { label: "Error", cls: "error", explain: "The request could not be served." },
  };
  const STAGES = ["embed", "cache", "verify", "retrieve", "route", "wait", "llm_ttft", "llm_total", "total"];
  const STAGE_COLOR = {
    embed: "var(--st-embed)", cache: "var(--st-cache)", verify: "var(--st-verify)", retrieve: "var(--st-retrieve)",
    route: "var(--st-route)", wait: "var(--st-wait)", llm_ttft: "var(--st-llm)", llm_total: "var(--st-llm)", total: "var(--st-total)",
  };

  const $ = (id) => document.getElementById(id);
  const els = {
    form: $("ask-form"), q: $("q"), ask: $("ask"), stop: $("stop"), counter: $("counter"), chips: $("chips"),
    bypass: $("opt-bypass"), router: $("opt-router"), tier: $("opt-tier"),
    status: $("status"), answer: $("answer"), error: $("error"),
    sourcesCard: $("sources-card"), sources: $("sources"), uth: $("uth-body"),
  };

  // ------------------------------------------------------------------ utils
  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const fmtMs = (ms) => (ms == null ? "—" : ms >= 1000 ? (ms / 1000).toFixed(2) + " s" : ms >= 10 ? Math.round(ms) + " ms" : ms.toFixed(1) + " ms");
  const fmtInt = (n) => (n == null ? "—" : Number(n).toLocaleString());
  const fmtUsd = (v) => {
    if (v == null) return "—";
    if (v === 0) return "$0";
    const a = Math.abs(v);
    if (a >= 0.01) return (v < 0 ? "-$" : "$") + a.toFixed(4);
    return (v < 0 ? "-$" : "$") + a.toPrecision(3);
  };
  const fmtNum = (v, d = 3) => (v == null ? "—" : Number(v).toFixed(d));
  const safeUrl = (u) => (/^https?:\/\//i.test(u || "") ? u : null);

  function pathKey(meta) {
    if (!meta) return null;
    if (meta.path === "llm") return meta.tier === "t0" || /20b/.test(meta.model || "") ? "small" : "large";
    return meta.path;
  }
  function badge(meta, pending) {
    const k = pathKey(meta);
    const p = PATHS[k];
    if (!p) return `<span class="badge pending">${pending ? "Working…" : esc(meta?.path || "unknown")}</span>`;
    return `<span class="badge ${p.cls}">${esc(p.label)}</span>`;
  }

  // ------------------------------------------------------------------ light markdown (escape first, then format)
  function inline(text, srcMap) {
    // split out inline code first so nothing inside it is formatted
    const parts = String(text).split(/(`[^`\n]+`)/g);
    return parts.map((part) => {
      if (/^`[^`\n]+`$/.test(part)) return `<code>${esc(part.slice(1, -1))}</code>`;
      let s = esc(part);
      s = s.replace(/\*\*([^*\n]+?)\*\*/g, "<strong>$1</strong>");
      s = s.replace(/(^|[\s(])\*([^*\n]+?)\*(?=[\s).,;:!?]|$)/g, "$1<em>$2</em>");
      s = s.replace(/\[([^\]\n]+?)\]\((https?:\/\/[^\s)]+)\)/g, (m, label, url) => `<a href="${url}" target="_blank" rel="noopener noreferrer">${label}</a>`);
      // citations: [1] [1, 2] [doc-1] 【1】 【doc-1】
      s = s.replace(/\[((?:doc-)?\d+(?:\s*,\s*(?:doc-)?\d+)*)\]|【((?:doc-)?\d+(?:\s*,\s*(?:doc-)?\d+)*)】/g, (m, a, b) => {
        const nums = (a || b).split(",").map((x) => parseInt(x.replace("doc-", "").trim(), 10));
        return nums.map((n) => citeLink(n, srcMap)).join("");
      });
      return s;
    }).join("");
  }
  function citeLink(n, srcMap) {
    const src = srcMap && srcMap.get(n);
    const url = src && safeUrl(src.url);
    if (!url) return `<span class="cite${srcMap ? " missing" : ""}">${n}</span>`;
    return `<a class="cite" href="${esc(url)}" target="_blank" rel="noopener noreferrer" data-n="${n}" title="${esc(src.title)}">${n}</a>`;
  }
  function renderMarkdown(src, srcMap) {
    const lines = String(src || "").replace(/\r\n?/g, "\n").split("\n");
    const out = [];
    let i = 0;
    const isBlockStart = (l) => /^```/.test(l) || /^\s*[-*+]\s+/.test(l) || /^\s*\d+[.)]\s+/.test(l) || /^#{1,6}\s/.test(l);
    while (i < lines.length) {
      const line = lines[i];
      if (/^```/.test(line)) {
        const buf = [];
        i++;
        while (i < lines.length && !/^```/.test(lines[i])) buf.push(lines[i++]);
        i++; // closing fence (or EOF while streaming)
        out.push(`<pre><code>${esc(buf.join("\n"))}</code></pre>`);
      } else if (/^\s*[-*+]\s+/.test(line) || /^\s*\d+[.)]\s+/.test(line)) {
        const ordered = /^\s*\d+[.)]\s+/.test(line);
        const re = ordered ? /^\s*\d+[.)]\s+/ : /^\s*[-*+]\s+/;
        const items = [];
        while (i < lines.length && re.test(lines[i])) {
          let item = lines[i].replace(re, "");
          i++;
          while (i < lines.length && /^\s{2,}\S/.test(lines[i]) && !isBlockStart(lines[i].trimStart())) item += " " + lines[i++].trim();
          items.push(`<li>${inline(item, srcMap)}</li>`);
        }
        out.push(ordered ? `<ol>${items.join("")}</ol>` : `<ul>${items.join("")}</ul>`);
      } else if (/^#{1,6}\s/.test(line)) {
        out.push(`<h4>${inline(line.replace(/^#{1,6}\s+/, ""), srcMap)}</h4>`);
        i++;
      } else if (!line.trim()) {
        i++;
      } else {
        const buf = [];
        while (i < lines.length && lines[i].trim() && !isBlockStart(lines[i])) buf.push(lines[i++].trim());
        out.push(`<p>${inline(buf.join(" "), srcMap)}</p>`);
      }
    }
    return out.join("");
  }

  // ------------------------------------------------------------------ SSE over fetch
  async function* sseEvents(resp) {
    const reader = resp.body.getReader();
    const dec = new TextDecoder();
    let buf = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true }).replace(/\r\n/g, "\n");
      let idx;
      while ((idx = buf.indexOf("\n\n")) >= 0) {
        const frame = buf.slice(0, idx);
        buf = buf.slice(idx + 2);
        let event = "message";
        const data = [];
        for (const l of frame.split("\n")) {
          if (l.startsWith("event:")) event = l.slice(6).trim();
          else if (l.startsWith("data:")) data.push(l.slice(5).replace(/^ /, ""));
        }
        if (!data.length) continue;
        let parsed;
        try { parsed = JSON.parse(data.join("\n")); } catch { parsed = { raw: data.join("\n") }; }
        yield { event, data: parsed };
      }
    }
  }

  // ------------------------------------------------------------------ state + rendering
  let controller = null;
  let tick = null;
  let raf = 0;
  let streamed = "";

  function setStatus(text, busy) {
    els.status.innerHTML = text ? `${busy ? '<span class="dot"></span>' : ""}${esc(text)}` : "";
  }
  function showError(err) {
    els.error.hidden = false;
    const ra = err.retry_after_s != null ? ` Retry in ~${Math.ceil(err.retry_after_s)} s.` : "";
    els.error.innerHTML = `<div class="error-box"><strong>${esc(err.type || "error")}</strong> — ${esc(err.message || "Request failed")}${esc(ra)}${err.request_id ? `<div class="small mono">request ${esc(err.request_id)}</div>` : ""}</div>`;
  }
  function scheduleAnswerRender() {
    if (raf) return;
    raf = requestAnimationFrame(() => {
      raf = 0;
      els.answer.innerHTML = renderMarkdown(streamed, null) || '<p class="placeholder">…</p>';
    });
  }
  function renderSources(sources) {
    if (!sources || !sources.length) { els.sourcesCard.hidden = true; return; }
    els.sourcesCard.hidden = false;
    els.sources.innerHTML = sources.map((s) => {
      const url = safeUrl(s.url);
      const title = url ? `<a href="${esc(url)}" target="_blank" rel="noopener noreferrer">${esc(s.title)}</a>` : esc(s.title);
      const crumb = (s.heading_path || []).length ? `<div class="crumb">${(s.heading_path || []).map(esc).join(" › ")}</div>` : "";
      const urlLine = url ? `<div class="crumb mono">${esc(url.replace(/^https?:\/\//, ""))}</div>` : "";
      return `<li id="src-${s.n}" data-n="${s.n}"><span class="n">[${s.n}]</span><div><div class="t">${title}</div>${crumb}${urlLine}</div>
        <div class="meta"><div class="num">score ${fmtNum(s.score)}</div><div>${s.cited ? '<span class="pill good">cited</span>' : '<span class="pill">retrieved</span>'}</div></div></li>`;
    }).join("");
  }
  function sourceMap(sources) {
    const m = new Map();
    (sources || []).forEach((s) => m.set(s.n, s));
    return m;
  }

  function renderRoutePreview(d) {
    const meta = { path: d.path, tier: d.tier, model: d.model };
    els.uth.innerHTML = `${badge(meta, !d.path)}
      <dl class="kv" style="margin-top:12px">
        <dt>tier</dt><dd>${esc(d.tier || "—")}</dd>
        <dt>model</dt><dd class="mono">${esc(d.model || "—")}</dd>
        ${d.cache ? `<dt>cache</dt><dd>${esc(typeof d.cache === "object" ? JSON.stringify(d.cache) : d.cache)}</dd>` : ""}
      </dl><p class="muted small">Streaming… full details arrive with the final event.</p>`;
  }

  function waterfall(lat) {
    if (!lat || !Object.keys(lat).length) return '<p class="muted small">No timings.</p>';
    const seq = ["embed", "cache", "verify", "retrieve", "route", "wait", "llm_total"];
    const offsets = {};
    let t = 0;
    for (const s of seq) { if (lat[s] != null) { offsets[s] = t; t += lat[s]; } }
    if (lat.llm_ttft != null) offsets.llm_ttft = offsets.llm_total ?? t;
    const total = lat.total ?? t;
    offsets.total = 0;
    const scale = Math.max(total, t, 1);
    const known = STAGES.filter((s) => lat[s] != null);
    const extra = Object.keys(lat).filter((s) => !STAGES.includes(s));
    const rows = [...known, ...extra].map((s) => {
      const off = offsets[s] ?? 0;
      const left = (off / scale) * 100;
      const width = Math.max(0.4, (lat[s] / scale) * 100);
      return `<div class="wf-row" title="${esc(s)}: ${fmtMs(lat[s])}"><span class="wf-label">${esc(s)}</span>
        <span class="wf-track"><span class="wf-bar" style="left:${left.toFixed(2)}%;width:${Math.min(width, 100 - left).toFixed(2)}%;background:${STAGE_COLOR[s] || "var(--st-total)"}"></span></span>
        <span class="wf-ms">${fmtMs(lat[s])}</span></div>`;
    });
    return `<div class="waterfall">${rows.join("")}</div>`;
  }

  function renderUnderTheHood(result) {
    const m = result.meta || {};
    const c = m.cache || {};
    const r = m.route;
    const tk = m.tokens || {};
    const key = pathKey(m);
    const p = PATHS[key];
    const isHit = m.path === "cache_exact" || m.path === "cache_semantic";
    const saved = m.counterfactual_usd != null ? m.counterfactual_usd - (m.estimated_usd || 0) : null;
    const savedPct = m.counterfactual_usd ? (saved / m.counterfactual_usd) * 100 : null;
    const q = m.quota;
    const sections = [];

    sections.push(`<div>${badge(m)}${m.replay ? ' <span class="pill">replay</span>' : ""}${m.refusal ? ' <span class="pill warn">refusal</span>' : ""}
      ${p ? `<p class="path-explain">${esc(p.explain)}</p>` : ""}
      <div class="muted small mono" style="margin-top:6px">request ${esc(m.request_id)}</div></div>`);

    // cache
    const rej = (c.rejected || []).map((x) => `<tr><td>${esc(x.query)}</td><td class="r">${fmtNum(x.similarity)}</td><td>${esc(x.reason)}${x.verifier_score != null ? ` (${fmtNum(x.verifier_score, 2)})` : ""}</td></tr>`).join("");
    sections.push(`<div class="section"><h3>Cache</h3><dl class="kv">
      <dt>layer</dt><dd>${esc(c.layer || (isHit ? m.path : "miss"))}</dd>
      ${c.similarity != null ? `<dt>similarity</dt><dd class="num">${fmtNum(c.similarity)}</dd>` : ""}
      ${c.verifier_score != null ? `<dt>verifier</dt><dd class="num">${fmtNum(c.verifier_score)}</dd>` : ""}
      ${c.matched_query ? `<dt>matched question</dt><dd>“${esc(c.matched_query)}”</dd>` : ""}
      ${!isHit ? `<dt>written</dt><dd>${c.written ? '<span class="pill good">yes</span>' : '<span class="pill">no</span>'} ${esc(c.write_reason || "")}</dd>` : ""}
      </dl>${rej ? `<div style="margin-top:8px"><div class="muted small">Rejected candidates</div><table class="mini"><thead><tr><th>question</th><th class="r">sim</th><th>reason</th></tr></thead><tbody>${rej}</tbody></table></div>` : ""}</div>`);

    // routing + model
    if (r || m.model) {
      sections.push(`<div class="section"><h3>Routing &amp; model</h3><dl class="kv">
        ${r ? `<dt>router</dt><dd>${esc(r.router)}${r.quota_adjusted ? ' <span class="pill warn">quota-adjusted</span>' : ""}</dd>` : ""}
        ${r && r.score != null ? `<dt>score</dt><dd class="num">${fmtNum(r.score)}${r.threshold != null ? ` <span class="muted">vs threshold ${fmtNum(r.threshold)}</span>` : ""}</dd>` : ""}
        <dt>tier</dt><dd>${esc(m.tier || r?.tier || "—")}${r && r.escalate_to ? ` → escalate to ${esc(r.escalate_to)}` : ""}</dd>
        <dt>model</dt><dd class="mono">${esc(m.model || "—")}</dd>
        <dt>effort</dt><dd>${esc(m.reasoning_effort || "—")}</dd>
        </dl>${r && r.reasons && r.reasons.length ? `<ul class="reasons">${r.reasons.map((x) => `<li>${esc(x)}</li>`).join("")}</ul>` : ""}</div>`);
    }

    // tokens + cost
    sections.push(`<div class="section"><h3>Tokens${tk.estimated ? ' <span class="pill">estimated</span>' : ""}</h3><div class="tiles">
      <div class="tile"><div class="k">prompt</div><div class="v">${fmtInt(tk.prompt)}</div></div>
      <div class="tile"><div class="k">reasoning</div><div class="v">${fmtInt(tk.reasoning)}</div></div>
      <div class="tile"><div class="k">output</div><div class="v">${fmtInt(tk.output)}</div></div></div></div>`);
    sections.push(`<div class="section"><h3>Cost${m.cost_complete === false ? ' <span class="pill warn">incomplete</span>' : ""}</h3><div class="tiles">
      <div class="tile"><div class="k">this request</div><div class="v">${fmtUsd(m.estimated_usd)}</div></div>
      <div class="tile"><div class="k">counterfactual</div><div class="v">${fmtUsd(m.counterfactual_usd)}</div></div>
      <div class="tile"><div class="k">saved</div><div class="v ${saved > 0 ? "good" : ""}">${fmtUsd(saved)}${savedPct != null ? `<div class="small muted">${savedPct.toFixed(0)}%</div>` : ""}</div></div></div>
      <p class="muted small" style="margin:6px 0 0">Counterfactual = the same request on the large tier, at paid list prices.</p></div>`);

    // quota
    if (q || m.ratelimit_wait_ms) {
      const row = (k, v) => (v == null ? "" : `<dt>${k}</dt><dd class="num">${fmtInt(Math.round(v))}</dd>`);
      sections.push(`<div class="section"><h3>Quota</h3><dl class="kv">
        <dt>rate-limit wait</dt><dd class="num">${fmtMs(m.ratelimit_wait_ms || 0)}</dd>
        ${q ? `<dt>model</dt><dd class="mono">${esc(q.model)} <span class="pill">${esc(q.source)}</span></dd>
        ${row("tokens/min left", q.tpm_remaining)}${row("req/min left", q.rpm_remaining)}${row("req/day left", q.rpd_remaining)}${row("tokens/day left", q.tpd_remaining)}
        ${q.reset_tokens_s != null ? `<dt>tokens reset</dt><dd class="num">${fmtNum(q.reset_tokens_s, 1)} s</dd>` : ""}
        ${q.exhausted_until ? `<dt>exhausted until</dt><dd>${esc(q.exhausted_until)}</dd>` : ""}` : ""}
        </dl></div>`);
    }

    // latency
    sections.push(`<div class="section"><h3>Latency</h3>${waterfall(m.latency_ms)}</div>`);

    // attempts
    if ((m.attempts || []).length) {
      const rows = m.attempts.map((a, i) => `<tr><td class="r">${i + 1}</td><td class="mono">${esc(a.model)}</td><td>${a.outcome === "ok" ? '<span class="pill good">ok</span>' : `<span class="pill bad">${esc(a.outcome)}</span>`}${a.status_code ? ` ${esc(a.status_code)}` : ""}</td><td class="r">${fmtMs(a.wait_ms)}</td><td class="r">${fmtMs(a.latency_ms)}</td></tr>`).join("");
      sections.push(`<div class="section"><h3>Attempts</h3><table class="mini"><thead><tr><th class="r">#</th><th>model</th><th>outcome</th><th class="r">wait</th><th class="r">latency</th></tr></thead><tbody>${rows}</tbody></table></div>`);
    }

    sections.push(`<div class="section"><details class="raw"><summary>Raw meta JSON</summary><pre>${esc(JSON.stringify(m, null, 2))}</pre></details>
      <p class="small" style="margin:10px 0 0"><a href="/stats">Live stats →</a></p></div>`);
    els.uth.innerHTML = sections.join("");
  }

  function renderFinal(result) {
    const srcMap = sourceMap(result.sources);
    els.answer.classList.remove("streaming");
    els.answer.innerHTML = renderMarkdown(result.answer, srcMap) || '<p class="placeholder">(empty answer)</p>';
    renderSources(result.sources);
    renderUnderTheHood(result);
  }

  // ------------------------------------------------------------------ run a query
  async function ask(query) {
    if (controller) controller.abort();
    controller = new AbortController();
    const myController = controller;
    streamed = "";
    els.error.hidden = true;
    els.sourcesCard.hidden = true;
    els.answer.classList.add("streaming");
    els.answer.innerHTML = "";
    els.ask.disabled = true;
    els.stop.hidden = false;
    els.uth.innerHTML = `${badge(null, true)}`;
    const t0 = performance.now();
    clearInterval(tick);
    tick = setInterval(() => setStatus(`${((performance.now() - t0) / 1000).toFixed(1)} s`, true), 100);
    const options = { bypass_cache: els.bypass.checked };
    if (els.router.value) options.router = els.router.value;
    if (els.tier.value) options.force_tier = els.tier.value;
    let gotFinal = false;
    try {
      const resp = await fetch("/v1/query/stream", {
        method: "POST",
        headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
        body: JSON.stringify({ query, options }),
        signal: myController.signal,
      });
      if (!resp.ok) {
        let body = null;
        try { body = await resp.json(); } catch { /* not json */ }
        const err = (body && body.error) || { type: `http_${resp.status}`, message: resp.statusText };
        if (!err.request_id) err.request_id = resp.headers.get("X-Request-ID");
        throw Object.assign(new Error(err.message), { envelope: err });
      }
      for await (const ev of sseEvents(resp)) {
        if (ev.event === "start") {
          setStatus(`request ${ev.data.request_id || ""}`, true);
        } else if (ev.event === "route") {
          renderRoutePreview(ev.data);
        } else if (ev.event === "token") {
          streamed += ev.data.delta || "";
          scheduleAnswerRender();
        } else if (ev.event === "final") {
          gotFinal = true;
          if (raf) { cancelAnimationFrame(raf); raf = 0; }
          renderFinal(ev.data);
        } else if (ev.event === "error") {
          throw Object.assign(new Error(ev.data.message), { envelope: ev.data });
        }
      }
      if (!gotFinal) throw Object.assign(new Error("Stream ended without a final event"), { envelope: { type: "stream_incomplete", message: "Stream ended without a final event" } });
      setStatus(`done in ${((performance.now() - t0) / 1000).toFixed(2)} s`, false);
    } catch (e) {
      if (e.name === "AbortError") {
        setStatus("stopped", false);
      } else {
        const env = e.envelope || { type: "network_error", message: e.message };
        showError(env);
        setStatus("failed", false);
        if (!gotFinal) {
          els.uth.innerHTML = `${badge({ path: "error" })}<p class="path-explain">${esc(PATHS.error.explain)}</p>`;
          if (!streamed) els.answer.innerHTML = "";
        }
      }
    } finally {
      if (controller === myController) {
        clearInterval(tick);
        els.answer.classList.remove("streaming");
        els.ask.disabled = false;
        els.stop.hidden = true;
        controller = null;
      }
    }
  }

  // ------------------------------------------------------------------ wiring
  function updateCounter() {
    const n = els.q.value.trim().length;
    els.counter.textContent = `${n} / ${MAX_CHARS}`;
    els.counter.classList.toggle("over", n > MAX_CHARS);
  }
  els.chips.innerHTML = Object.entries(SUGGESTIONS).map(([group, qs]) =>
    `<div class="chip-group"><span class="label">${esc(group)}</span>${qs.map((q) => `<button type="button" class="chip" data-q="${esc(q)}">${esc(q)}</button>`).join("")}</div>`
  ).join("");
  els.chips.addEventListener("click", (e) => {
    const b = e.target.closest(".chip");
    if (!b) return;
    els.q.value = b.dataset.q;
    updateCounter();
    ask(b.dataset.q);
  });
  els.form.addEventListener("submit", (e) => {
    e.preventDefault();
    const q = els.q.value.trim();
    if (!q) return;
    if (q.length > MAX_CHARS) { showError({ type: "validation_error", message: `Question is longer than ${MAX_CHARS} characters.` }); return; }
    ask(q);
  });
  els.q.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); els.form.requestSubmit(); }
  });
  els.q.addEventListener("input", updateCounter);
  els.stop.addEventListener("click", () => controller && controller.abort());
  // highlight a source when hovering its citation
  els.answer.addEventListener("mouseover", (e) => {
    const c = e.target.closest(".cite[data-n]");
    document.querySelectorAll(".sources li.hl").forEach((li) => li.classList.remove("hl"));
    if (c) document.getElementById(`src-${c.dataset.n}`)?.classList.add("hl");
  });
  updateCounter();
  const initial = new URLSearchParams(location.search).get("q");
  if (initial) { els.q.value = initial; updateCounter(); ask(initial.trim()); }

  // exported for tests in the console
  window.TokenWise = { renderMarkdown, sseEvents };
})();
