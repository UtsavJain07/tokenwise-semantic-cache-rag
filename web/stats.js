/* TokenWise — live stats page. Polls GET /v1/stats every 3 s. Inline SVG charts, no dependencies. */
"use strict";

(() => {
  const POLL_MS = 3000;
  const TIER_COLORS = ["var(--series-1)", "var(--series-2)", "var(--series-3)", "var(--series-4)"];
  const PATH_LABEL = {
    cache_exact: "Exact cache", cache_semantic: "Semantic cache", llm: "LLM", llm_escalated: "Escalated",
    llm_fallback: "Fallback", error: "Error", overall: "All requests",
  };
  const PATH_ORDER = ["cache_exact", "cache_semantic", "llm", "llm_escalated", "llm_fallback", "error"];
  const $ = (id) => document.getElementById(id);
  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const pct = (x, d = 0) => (x == null ? "—" : (x * 100).toFixed(d) + "%");
  const fmtMs = (ms) => (ms == null ? "—" : ms >= 1000 ? (ms / 1000).toFixed(2) + " s" : Math.round(ms) + " ms");
  const fmtInt = (n) => (n == null ? "—" : Math.round(n).toLocaleString());
  const fmtUsd = (v) => {
    if (v == null) return "—";
    const a = Math.abs(v);
    if (a === 0) return "$0";
    if (a >= 1) return "$" + v.toFixed(2);
    if (a >= 0.01) return "$" + v.toFixed(3);
    return "$" + v.toPrecision(2);
  };
  const hhmm = (t) => new Date(t * 1000).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });

  let windowS = 3600;
  try { windowS = parseInt(localStorage.getItem("tw-stats-window") || "3600", 10) || 3600; } catch { /* storage blocked */ }
  let timer = null;
  let lastOk = 0;
  let last = null;

  // ------------------------------------------------------------------ KPIs
  function renderKpis(s) {
    $("k-req").textContent = fmtInt(s.requests);
    const llm = (s.by_path.llm || 0) + (s.by_path.llm_escalated || 0) + (s.by_path.llm_fallback || 0);
    $("k-req-sub").innerHTML = `<b>${fmtInt(llm)}</b> reached an LLM · ${fmtInt((s.tokens.prompt || 0) + (s.tokens.reasoning || 0) + (s.tokens.output || 0))} tokens`;
    $("k-hit").textContent = pct(s.hit_rate, 1);
    $("k-hit-sub").innerHTML = `exact <b>${pct(s.hit_rate_exact, 1)}</b> · semantic <b>${pct(s.hit_rate_semantic, 1)}</b>`;
    $("k-usd").textContent = fmtUsd(s.estimated_usd);
    $("k-usd-sub").innerHTML = `vs <b>${fmtUsd(s.counterfactual_usd)}</b> always-large · saved <b>${fmtUsd(s.saved_usd)}</b> (${s.counterfactual_usd > 0 ? s.saved_pct.toFixed(0) + "%" : "—"})`;
    const errRate = s.requests ? s.errors / s.requests : 0;
    $("k-rel").textContent = s.requests ? pct(1 - errRate, 1) : "—";
    $("k-rel-sub").innerHTML = `<b>${fmtInt(s.errors)}</b> errors · <b>${fmtInt(s.failovers)}</b> failovers · wait p95 <b>${fmtMs(s.ratelimit_wait_ms_p95)}</b>`;
  }

  function renderMix(s) {
    const entries = Object.entries(s.by_tier).sort((a, b) => a[0].localeCompare(b[0]));
    const total = entries.reduce((a, [, n]) => a + n, 0);
    if (!total) { $("mix").innerHTML = '<p class="empty-note">No LLM-served requests in this window.</p>'; }
    else {
      const segs = entries.map(([t, n], i) => `<span style="width:${(n / total) * 100}%;background:${TIER_COLORS[i % TIER_COLORS.length]}" title="${esc(t)}: ${n} (${pct(n / total)})"></span>`).join("");
      const legend = entries.map(([t, n], i) => `<span><i style="background:${TIER_COLORS[i % TIER_COLORS.length]}"></i>${esc(t)} <b class="num">${pct(n / total)}</b> <span class="muted num">(${n})</span></span>`).join("");
      const models = Object.entries(s.by_model || {}).map(([m, n]) => `${esc(m)} ${n}`).join(" · ");
      $("mix").innerHTML = `<div class="stack" role="img" aria-label="LLM share by tier">${segs}</div><div class="legend">${legend}</div>${models ? `<p class="muted small" style="margin:8px 0 0">models: ${models}</p>` : ""}`;
    }
    const n = s.requests || 0;
    const rows = PATH_ORDER.filter((p) => s.by_path[p]).map((p) => `<tr><td>${esc(PATH_LABEL[p])}</td><td class="r">${fmtInt(s.by_path[p])}</td><td class="r">${pct(s.by_path[p] / n, 1)}</td></tr>`).join("");
    $("paths").innerHTML = rows ? `<table class="mini"><tbody>${rows}</tbody></table>` : '<p class="empty-note">No requests yet.</p>';
  }

  function renderLatency(s) {
    const keys = [...PATH_ORDER.filter((p) => s.p50_ms[p] != null), ...(s.p50_ms.overall != null ? ["overall"] : [])];
    const tb = $("lat").querySelector("tbody");
    tb.innerHTML = keys.length
      ? keys.map((p) => `<tr${p === "overall" ? ' style="font-weight:600"' : ""}><td>${esc(PATH_LABEL[p] || p)}</td><td class="r">${fmtInt(p === "overall" ? s.requests : s.by_path[p])}</td><td class="r">${fmtMs(s.p50_ms[p])}</td><td class="r">${fmtMs(s.p95_ms[p])}</td></tr>`).join("")
      : '<tr><td colspan="4" class="muted">No requests yet.</td></tr>';
    $("tokens").textContent = `Tokens — prompt ${fmtInt(s.tokens.prompt)} · reasoning ${fmtInt(s.tokens.reasoning)} · output ${fmtInt(s.tokens.output)}`;
  }

  function renderQuota(s) {
    const models = (s.quota || []).map((q) => q.model);
    if (!models.length) { $("quota").innerHTML = '<p class="empty-note">No quota data.</p>'; return; }
    $("quota").innerHTML = (s.quota || []).map((q) => {
      const h = s.headroom[q.model];
      const out = (s.exhausted || []).includes(q.model);
      const cls = out ? "out" : h != null && h < 0.2 ? "low" : "";
      const bits = [
        q.tpm_remaining != null && `tpm ${fmtInt(q.tpm_remaining)}`,
        q.rpm_remaining != null && `rpm ${fmtInt(q.rpm_remaining)}`,
        q.rpd_remaining != null && `rpd ${fmtInt(q.rpd_remaining)}`,
        q.tpd_remaining != null && `tpd ${fmtInt(q.tpd_remaining)}`,
      ].filter(Boolean);
      const status = out ? '<span class="pill bad">✕ exhausted</span>' : cls === "low" ? '<span class="pill warn">! low</span>' : "";
      return `<div class="quota-row"><span class="mono">${esc(q.model)}</span>
        <div class="qbar ${cls}" role="meter" aria-valuemin="0" aria-valuemax="100" aria-valuenow="${h == null ? 0 : Math.round(h * 100)}" aria-label="${esc(q.model)} headroom"><span style="width:${h == null ? 0 : Math.max(0, Math.min(1, h)) * 100}%"></span></div>
        <span class="num">${h == null ? "—" : pct(h)} ${status}</span>
        <div class="quota-detail">${bits.length ? bits.join(" · ") + " remaining" : "no live counters yet"} · source ${esc(q.source)}</div></div>`;
    }).join("");
  }

  function renderSeriesTable(s) {
    const pts = (s.series || []).filter((p) => p.requests).slice(-30).reverse();
    $("series-table").innerHTML = pts.length
      ? `<table class="mini"><thead><tr><th>minute</th><th class="r">requests</th><th class="r">cache hits</th><th class="r">LLM</th><th class="r">spent</th><th class="r">counterfactual</th><th class="r">p95</th></tr></thead><tbody>${pts.map((p) => `<tr><td>${hhmm(p.t)}</td><td class="r">${p.requests}</td><td class="r">${p.hits}</td><td class="r">${p.llm}</td><td class="r">${fmtUsd(p.usd)}</td><td class="r">${fmtUsd(p.counterfactual_usd)}</td><td class="r">${fmtMs(p.p95_ms)}</td></tr>`).join("")}</tbody></table>`
      : '<p class="empty-note">No traffic in this window.</p>';
  }

  // ------------------------------------------------------------------ line chart (one series, one axis)
  function niceMax(v) {
    if (v <= 0) return 1;
    const p = Math.pow(10, Math.floor(Math.log10(v)));
    for (const m of [1, 2, 2.5, 5, 10]) if (m * p >= v) return m * p;
    return 10 * p;
  }
  function lineChart(el, points, { fmt, label }) {
    const W = Math.max(280, el.clientWidth || 600);
    const H = 170;
    const m = { l: 44, r: 10, t: 10, b: 22 };
    const iw = W - m.l - m.r;
    const ih = H - m.t - m.b;
    const vals = points.map((p) => p.v).filter((v) => v != null);
    if (!points.length) { el.innerHTML = '<p class="empty-note">No data.</p>'; return; }
    const ymax = niceMax(Math.max(0, ...vals));
    const t0 = points[0].t;
    const t1 = points[points.length - 1].t;
    const x = (t) => m.l + (t1 === t0 ? iw / 2 : ((t - t0) / (t1 - t0)) * iw);
    const y = (v) => m.t + ih - (v / ymax) * ih;
    // path with gaps where v == null
    let d = "";
    let area = "";
    let seg = [];
    const flush = () => {
      if (!seg.length) return;
      d += "M" + seg.map((p) => `${x(p.t).toFixed(1)},${y(p.v).toFixed(1)}`).join("L");
      area += `M${x(seg[0].t).toFixed(1)},${y(0)}L` + seg.map((p) => `${x(p.t).toFixed(1)},${y(p.v).toFixed(1)}`).join("L") + `L${x(seg[seg.length - 1].t).toFixed(1)},${y(0)}Z`;
      seg = [];
    };
    for (const p of points) { if (p.v == null) flush(); else seg.push(p); }
    flush();
    const yt = [0, 0.25, 0.5, 0.75, 1].map((f) => f * ymax);
    const nx = Math.min(6, Math.max(2, Math.floor(iw / 90)));
    const xt = Array.from({ length: nx }, (_, i) => t0 + ((t1 - t0) * i) / (nx - 1));
    const lone = points.filter((p, i) => p.v != null && (points[i - 1]?.v == null) && (points[i + 1]?.v == null));
    el.innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(label)}">
      <g class="axis">${yt.map((v) => `<line class="gridline" x1="${m.l}" x2="${W - m.r}" y1="${y(v)}" y2="${y(v)}"/><text x="${m.l - 6}" y="${y(v) + 3.5}" text-anchor="end">${esc(fmt(v))}</text>`).join("")}
      ${xt.map((t) => `<text x="${x(t)}" y="${H - 6}" text-anchor="middle">${hhmm(t)}</text>`).join("")}</g>
      <path class="area" d="${area}"/><path class="line" d="${d}"/>
      ${lone.map((p) => `<circle class="marker" r="3.5" cx="${x(p.t)}" cy="${y(p.v)}"/>`).join("")}
      <g class="hover" visibility="hidden"><line class="cross" y1="${m.t}" y2="${m.t + ih}"/><circle class="marker" r="5"/></g>
      <rect x="${m.l}" y="${m.t}" width="${iw}" height="${ih}" fill="transparent" class="hit"/>
    </svg><div class="tooltip" hidden></div>`;
    const svg = el.querySelector("svg");
    const hover = svg.querySelector(".hover");
    const cross = hover.querySelector("line");
    const dot = hover.querySelector("circle");
    const tip = el.querySelector(".tooltip");
    const hit = svg.querySelector(".hit");
    const move = (ev) => {
      const r = svg.getBoundingClientRect();
      const px = ((ev.clientX - r.left) / r.width) * W;
      const t = t0 + ((px - m.l) / iw) * (t1 - t0);
      let best = 0;
      for (let i = 1; i < points.length; i++) if (Math.abs(points[i].t - t) < Math.abs(points[best].t - t)) best = i;
      const p = points[best];
      const cx = x(p.t);
      cross.setAttribute("x1", cx); cross.setAttribute("x2", cx);
      if (p.v != null) { dot.setAttribute("cx", cx); dot.setAttribute("cy", y(p.v)); dot.setAttribute("visibility", "visible"); }
      else dot.setAttribute("visibility", "hidden");
      hover.setAttribute("visibility", "visible");
      tip.hidden = false;
      tip.innerHTML = `<div class="tt-k">${hhmm(p.t)}</div><div><b>${p.v == null ? "no data" : esc(fmt(p.v))}</b> ${esc(label)}</div>`;
      const left = (cx / W) * r.width;
      tip.style.left = Math.min(Math.max(0, left + 10), r.width - tip.offsetWidth) + "px";
      tip.style.top = "6px";
    };
    hit.addEventListener("pointermove", move);
    hit.addEventListener("pointerleave", () => { hover.setAttribute("visibility", "hidden"); tip.hidden = true; });
  }

  function renderCharts(s) {
    const pts = s.series || [];
    lineChart($("chart-req"), pts.map((p) => ({ t: p.t, v: p.requests })), { fmt: (v) => (Number.isInteger(v) ? String(v) : v.toFixed(1)), label: "requests / min" });
    lineChart($("chart-p95"), pts.map((p) => ({ t: p.t, v: p.p95_ms })), { fmt: (v) => fmtMs(v), label: "p95 latency" });
  }

  // ------------------------------------------------------------------ polling
  function render(s) {
    last = s;
    renderKpis(s);
    renderMix(s);
    renderLatency(s);
    renderQuota(s);
    renderCharts(s);
    renderSeriesTable(s);
  }
  async function poll() {
    clearTimeout(timer);
    try {
      const r = await fetch(`/v1/stats?window_s=${windowS}`, { headers: { Accept: "application/json" } });
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      render(await r.json());
      lastOk = Date.now();
      $("live").classList.remove("stale");
      $("live-text").textContent = `live · updated ${new Date().toLocaleTimeString()}`;
    } catch (e) {
      $("live").classList.add("stale");
      $("live-text").textContent = `offline (${e.message})${lastOk ? " · last update " + new Date(lastOk).toLocaleTimeString() : ""}`;
    } finally {
      if (!document.hidden) timer = setTimeout(poll, POLL_MS);
    }
  }
  document.addEventListener("visibilitychange", () => { if (!document.hidden) poll(); else clearTimeout(timer); });
  const seg = $("window");
  const syncSeg = () => seg.querySelectorAll("button").forEach((b) => b.setAttribute("aria-pressed", String(+b.dataset.w === windowS)));
  seg.addEventListener("click", (e) => {
    const b = e.target.closest("button[data-w]");
    if (!b) return;
    windowS = +b.dataset.w;
    try { localStorage.setItem("tw-stats-window", String(windowS)); } catch { /* ignore */ }
    syncSeg();
    poll();
  });
  let rz = 0;
  window.addEventListener("resize", () => { clearTimeout(rz); rz = setTimeout(() => last && renderCharts(last), 150); });
  syncSeg();
  poll();
})();
