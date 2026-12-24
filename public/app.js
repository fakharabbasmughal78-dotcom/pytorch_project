/* F1 Tyre Lab dashboard logic (no build step, vanilla JS + Chart.js 4.4.1). */
(() => {
  "use strict";

  const TABS = [
    { id: "overview", label: "Overview" },
    { id: "data_model", label: "Data and model" },
    { id: "training", label: "Training" },
    { id: "tuning", label: "Tuning" },
    { id: "mlflow", label: "MLflow runs" },
    { id: "results", label: "Results" },
    { id: "predict", label: "Predict" },
    { id: "explain", label: "Explain" },
    { id: "quality", label: "Data quality" },
    { id: "update", label: "Update" },
  ];

  const COLORS = {
    red: "#e10600",
    teal: "#009E73",
    amber: "#E69F00",
    vermilion: "#D55E00",
    white: "#e8eaf0",
    muted: "#98a0b3",
    line: "#2a2f3a",
    panel: "#171a21",
    panel2: "#1e222b",
    warn: "#ffb020",
    ok: "#39b54a",
  };

  const COMPOUND_COLOR = {
    SOFT: COLORS.red,
    MEDIUM: COLORS.amber,
    HARD: COLORS.white,
  };

  const state = {
    tab: "overview",
    data: {},
    charts: new Map(),
    chartSpecs: new Map(),
    modalChart: null,
    selectedTrialRunId: "",
    compoundFilter: "ALL",
    selectedCircuit: "",
    apiLive: false,
    apiModelAvailable: false,
    mlflowFilterKind: "all",
    mlflowSearch: "",
    mlflowSortKey: "best_val_mae",
    mlflowSortDir: "asc",
    compareIds: new Set(),
    trialSortKey: "best_val_mae",
    trialSortDir: "asc",
    lastPredictResult: null,
    lastPredictError: null,
    predictForm: null,
    predictDirty: false,
  };

  // ---- helpers ----------------------------------------------------------------
  const $ = (sel, root = document) => root.querySelector(sel);
  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  }[c]));
  const fmt = (v, d = 4) => (v === null || v === undefined || Number.isNaN(Number(v)) ? "—" : Number(v).toFixed(d));
  const fmtInt = (v) => (v === null || v === undefined ? "—" : Number(v).toLocaleString("en-US"));

  function downloadCsv(filename, columns, rows) {
    const csvCell = (val) => {
      const s = val === null || val === undefined ? "" : String(val);
      return /[",\n\r]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
    };
    const header = columns.map((c) => csvCell(c.label)).join(",");
    const body = rows.map((r) => columns.map((c) => csvCell(r[c.key])).join(",")).join("\n");
    const blob = new Blob([`${header}\n${body}\n`], { type: "text/csv;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  }

  function destroyPageCharts() {
    for (const ch of state.charts.values()) ch.destroy();
    state.charts.clear();
    state.chartSpecs.clear();
  }

  // ---- chart vertical marker plugin (best / overfitting epochs) ---------------
  const vLinePlugin = {
    id: "vLines",
    afterDatasetsDraw(chart, _args, pluginOpts) {
      const markers = pluginOpts?.markers || [];
      if (!markers.length) return;
      const { ctx, chartArea, scales } = chart;
      const xScale = scales.x;
      if (!xScale || !chartArea) return;

      for (const m of markers) {
        let px;
        if (xScale.type === "category") {
          const idx = chart.data.labels.indexOf(m.value);
          if (idx < 0) continue;
          px = xScale.getPixelForValue(idx);
        } else {
          px = xScale.getPixelForValue(m.value);
        }
        if (px < chartArea.left || px > chartArea.right) continue;
        ctx.save();
        ctx.strokeStyle = m.color;
        ctx.lineWidth = 1.6;
        ctx.setLineDash(m.dash || [5, 4]);
        ctx.beginPath();
        ctx.moveTo(px, chartArea.top);
        ctx.lineTo(px, chartArea.bottom);
        ctx.stroke();
        ctx.setLineDash([]);
        ctx.fillStyle = m.color;
        ctx.font = "11px system-ui, sans-serif";
        ctx.textAlign = px > chartArea.right - 90 ? "right" : "left";
        ctx.fillText(m.label, px + (px > chartArea.right - 90 ? -4 : 4), chartArea.top + 12 + (m.yOffset || 0));
        ctx.restore();
      }
    },
  };

  function chartDefaults() {
    return {
      responsive: true,
      maintainAspectRatio: false,
      animation: false,
      plugins: {
        legend: { labels: { color: COLORS.text, boxWidth: 12, font: { size: 12 } } },
        tooltip: {
          backgroundColor: COLORS.panel2,
          titleColor: COLORS.white,
          bodyColor: COLORS.text,
          borderColor: COLORS.line,
          borderWidth: 1,
        },
      },
      scales: {
        x: { ticks: { color: COLORS.muted }, grid: { color: COLORS.line }, title: { display: false, color: COLORS.muted } },
        y: { ticks: { color: COLORS.muted }, grid: { color: COLORS.line }, title: { display: false, color: COLORS.muted } },
      },
    };
  }

  function registerChartCard(spec) {
    state.chartSpecs.set(spec.id, spec);
    const canvas = document.getElementById(`cv-${spec.id}`);
    if (!canvas || typeof Chart === "undefined") return;
    if (!spec.rows || !spec.rows.length) return;
    const cfg = spec.buildConfig();
    if (!cfg) return;
    cfg.plugins = [...(cfg.plugins || []), vLinePlugin];
    const ch = new Chart(canvas, cfg);
    state.charts.set(spec.id, ch);
  }

  function cardHtml({ id, title, ref, val, pills = [], wide = false, body = "", hasExpand = true }) {
    const pillHtml = pills.map((p) => {
      const cls = p.kind === "warn" ? "badge warn" : p.kind === "ok" ? "badge ok" : p.kind === "best" ? "badge best" : "badge";
      return `<span class="${cls}"${p.ref ? ` data-ref="${esc(p.ref)}" tabindex="0"` : ""}>${esc(p.text)}</span>`;
    }).join("");
    const expandBtn = hasExpand
      ? `<button class="small" type="button" data-expand="${esc(id)}" data-ref="ui_expand">Expand</button>`
      : "";
    return `
      <section class="card${wide ? " wide" : ""}">
        <header>
          <h2 data-ref="${esc(ref)}"${val !== undefined ? ` data-val="${esc(val)}"` : ""} tabindex="0">${esc(title)}</h2>
          <div class="card-actions">${pillHtml}${expandBtn}</div>
        </header>
        ${body}
      </section>`;
  }

  function chartCardHtml(spec, extraPills = []) {
    const body = spec.rows && spec.rows.length
      ? `<div class="chartbox" data-ref="${esc(spec.ref)}" tabindex="0"><canvas id="cv-${esc(spec.id)}"></canvas></div>`
      : `<div class="empty">No data available for this chart.</div>`;
    return cardHtml({ id: spec.id, title: spec.title, ref: spec.ref, val: spec.val, pills: extraPills, wide: !!spec.wide, body });
  }

  function renderTableHtml(columns, rows, opts = {}) {
    const head = columns.map((c) => {
      const cls = [c.num ? "num" : "", opts.onSort ? "sortable" : ""].filter(Boolean).join(" ");
      const refAttr = c.ref ? ` data-ref="${esc(c.ref)}" tabindex="0"` : "";
      const sortAttr = opts.onSort ? ` data-sort="${esc(c.key)}"` : "";
      const arrow = opts.sortKey === c.key ? (opts.sortDir === "asc" ? " ▲" : " ▼") : "";
      return `<th class="${cls}"${refAttr}${sortAttr}>${esc(c.label)}${arrow}</th>`;
    }).join("");

    const body = rows.map((r) => {
      const trCls = r._rowClass ? ` class="${esc(r._rowClass)}"` : "";
      const tds = columns.map((c) => {
        const cls = [c.num ? "num" : "", c.wrap ? "wrap" : ""].filter(Boolean).join(" ");
        const content = c.render ? c.render(r[c.key], r) : esc(r[c.key] ?? "—");
        return `<td class="${cls}">${content}</td>`;
      }).join("");
      return `<tr${trCls}>${tds}</tr>`;
    }).join("");

    return `<div class="tablewrap"><table><thead><tr>${head}</tr></thead><tbody>${body || `<tr><td colspan="${columns.length}" class="muted">No rows.</td></tr>`}</tbody></table></div>`;
  }

  // ---- expand modal (Chart / Data / Method) -----------------------------------
  function closeModal() {
    const modal = $("#modal");
    modal.hidden = true;
    modal.innerHTML = "";
    if (state.modalChart) {
      state.modalChart.destroy();
      state.modalChart = null;
    }
  }

  function openExpandModal(id, activeTab = "chart") {
    const spec = state.chartSpecs.get(id);
    if (!spec) return;
    const modal = $("#modal");
    modal.hidden = false;

    const methodObj = spec.method || {};
    const glossary = (state.data.codeMap?.glossary || {})[spec.ref];
    const srcInfo = glossary?.source;

    let bodyHtml = "";
    if (activeTab === "chart") {
      bodyHtml = spec.rows?.length
        ? `<div class="chartbox big"><canvas id="modal-cv"></canvas></div>`
        : `<div class="empty">No chart rows available.</div>`;
    } else if (activeTab === "data") {
      bodyHtml = `
        <div class="toolbar">
          <span class="badge">${fmtInt(spec.rows.length)} rows plotted</span>
          <button type="button" class="small" id="modal-csv-btn" data-ref="ui_csv">Download CSV</button>
        </div>
        ${renderTableHtml(spec.columns || [], spec.rows || [])}`;
    } else {
      bodyHtml = `
        <h3>Method</h3>
        <p>${esc(methodObj.summary || glossary?.description || "")}</p>
        ${(methodObj.formula || glossary?.formula) ? `<div class="formula">${esc(methodObj.formula || glossary?.formula)}</div>` : ""}
        ${glossary?.why ? `<p><b>Why:</b> ${esc(glossary.why)}</p>` : ""}
        ${glossary?.limitation ? `<div class="callout warn"><b>Limitation:</b> ${esc(glossary.limitation)}</div>` : ""}
        ${srcInfo ? `<p class="muted">Source: <code>${esc(srcInfo.file)}:${srcInfo.start_line}-${srcInfo.end_line} ${esc(srcInfo.signature)}</code></p>` : ""}
        ${methodObj.notes ? `<ul>${methodObj.notes.map((n) => `<li>${esc(n)}</li>`).join("")}</ul>` : ""}`;
    }

    modal.innerHTML = `
      <div class="box">
        <div class="mhead">
          <h2 id="modal-title">${esc(spec.title)}</h2>
          <button type="button" class="small" id="modal-close">Close (Esc)</button>
        </div>
        <div class="mtabs">
          <button type="button" class="${activeTab === "chart" ? "on" : ""}" data-mtab="chart">Chart</button>
          <button type="button" class="${activeTab === "data" ? "on" : ""}" data-mtab="data">Data (${fmtInt((spec.rows || []).length)})</button>
          <button type="button" class="${activeTab === "method" ? "on" : ""}" data-mtab="method">Method</button>
        </div>
        <div class="mbody">${bodyHtml}</div>
      </div>`;

    $("#modal-close", modal).onclick = closeModal;
    modal.querySelectorAll("[data-mtab]").forEach((btn) => {
      btn.onclick = () => openExpandModal(id, btn.dataset.mtab);
    });
    const csvBtn = $("#modal-csv-btn", modal);
    if (csvBtn) {
      csvBtn.onclick = () => downloadCsv(`${spec.id}.csv`, spec.columns || [], spec.rows || []);
    }
    if (activeTab === "chart" && spec.rows?.length && typeof Chart !== "undefined") {
      if (state.modalChart) state.modalChart.destroy();
      const cfg = spec.buildConfig();
      cfg.plugins = [...(cfg.plugins || []), vLinePlugin];
      state.modalChart = new Chart($("#modal-cv", modal), cfg);
    }
  }

  // ---- hover / focus / click explanation tooltips -----------------------------
  function getGlossaryEntry(refId) {
    return (state.data.codeMap?.glossary || {})[refId] || null;
  }

  function showTooltipFor(el) {
    const refId = el.dataset.ref;
    const entry = getGlossaryEntry(refId);
    const tt = $("#tooltip");
    if (!entry) {
      tt.hidden = true;
      return;
    }
    const src = entry.source;
    const syms = Object.entries(entry.symbols || {})
      .map(([k, v]) => `<li><code>${esc(k)}</code>: ${esc(v)}</li>`)
      .join("");
    const valLine = el.dataset.val !== undefined
      ? `<div class="tt-val">Current value: ${esc(el.dataset.val)}</div>`
      : "";

    tt.innerHTML = `
      <div class="tt-title">${esc(entry.title)}</div>
      <div>${esc(entry.description)}</div>
      <div class="muted" style="margin-top:3px;">${esc(entry.why)}</div>
      ${src ? `<div class="tt-src">${esc(src.file)}:${src.start_line}-${src.end_line} ${esc(src.signature)}</div>` : ""}
      ${entry.formula ? `<div class="tt-formula">${esc(entry.formula)}</div>` : ""}
      ${syms ? `<ul class="tt-syms">${syms}</ul>` : ""}
      ${valLine}
      ${entry.limitation ? `<div class="tt-lim">Limitation: ${esc(entry.limitation)}</div>` : ""}
      <div class="tt-hint">Click to pin real source code &amp; VS Code link</div>`;

    tt.hidden = false;
    positionTooltip(el, tt);
  }

  function positionTooltip(anchor, tt) {
    const pad = 12;
    const rect = anchor.getBoundingClientRect();
    const tw = tt.offsetWidth || 380;
    const th = tt.offsetHeight || 220;
    let left = rect.left;
    if (left + tw > window.innerWidth - pad) left = window.innerWidth - tw - pad;
    if (left < pad) left = pad;

    let top = rect.bottom + 8;
    if (top + th > window.innerHeight - pad) {
      top = rect.top - th - 8;
    }
    if (top < pad) top = pad;
    tt.style.left = `${Math.round(left)}px`;
    tt.style.top = `${Math.round(top)}px`;
  }

  function hideTooltip() {
    $("#tooltip").hidden = true;
  }

  function openPinPanel(refId, currentVal) {
    const entry = getGlossaryEntry(refId);
    if (!entry) return;
    const panel = $("#pin-panel");
    const src = entry.source;
    const vscodeUrl = src ? `vscode://file/${src.abs_path}:${src.start_line}` : "#";
    const syms = Object.entries(entry.symbols || {})
      .map(([k, v]) => `<li><code>${esc(k)}</code>: ${esc(v)}</li>`)
      .join("");

    panel.hidden = false;
    panel.innerHTML = `
      <div class="pin-head">
        <strong>${esc(entry.title)}</strong>
        <button type="button" class="small" id="pin-close">Close</button>
      </div>
      <div class="pin-body">
        <p>${esc(entry.description)}</p>
        <p class="muted"><b>Why:</b> ${esc(entry.why)}</p>
        ${currentVal !== undefined ? `<p><span class="badge ok">Value: ${esc(currentVal)}</span></p>` : ""}
        ${entry.formula ? `<div class="formula">${esc(entry.formula)}</div>` : ""}
        ${syms ? `<h3>Symbols</h3><ul>${syms}</ul>` : ""}
        ${entry.limitation ? `<div class="callout warn"><b>Limitation:</b> ${esc(entry.limitation)}</div>` : ""}
        ${src ? `
          <h3>Source code</h3>
          <div class="muted"><code>${esc(src.file)}:${src.start_line}-${src.end_line}</code></div>
          <div class="muted" style="margin-top:2px;"><code>${esc(src.signature)}</code></div>
          <pre class="pin-code">${esc(src.snippet)}</pre>
          <a class="vscode-link" href="${esc(vscodeUrl)}">Open in VS Code (${esc(src.file)}:${src.start_line})</a>
        ` : ""}
      </div>`;
    $("#pin-close", panel).onclick = () => { panel.hidden = true; };
  }

  // Global delegated tooltip/pin listeners
  function bindExplanations() {
    document.addEventListener("pointerover", (ev) => {
      const el = ev.target.closest("[data-ref]");
      if (el) showTooltipFor(el);
    });
    document.addEventListener("pointerout", (ev) => {
      const from = ev.target.closest("[data-ref]");
      if (!from) return;
      const to = ev.relatedTarget?.closest?.("[data-ref]");
      if (to !== from) hideTooltip();
    });
    document.addEventListener("focusin", (ev) => {
      const el = ev.target.closest("[data-ref]");
      if (el) showTooltipFor(el);
    });
    document.addEventListener("focusout", (ev) => {
      const el = ev.target.closest("[data-ref]");
      if (el) hideTooltip();
    });
    document.addEventListener("click", (ev) => {
      const expBtn = ev.target.closest("[data-expand]");
      if (expBtn) {
        ev.preventDefault();
        hideTooltip();
        openExpandModal(expBtn.dataset.expand, "chart");
        return;
      }
      if (ev.target.id === "modal") {
        closeModal();
        return;
      }
      const refEl = ev.target.closest("[data-ref]");
      if (!refEl) return;
      // Don't interrupt normal form interaction or button clicks unless clicking a heading/kpi/badge/cell
      const tag = refEl.tagName;
      if (tag === "INPUT" || tag === "SELECT" || tag === "BUTTON" || tag === "A") return;
      openPinPanel(refEl.dataset.ref, refEl.dataset.val);
    });
    document.addEventListener("keydown", (ev) => {
      if (ev.key === "Escape") {
        closeModal();
        $("#pin-panel").hidden = true;
        hideTooltip();
      }
    });
  }

  // ---- TAB 1: Overview --------------------------------------------------------
  function renderOverview(main) {
    const s = state.data.summary || {};
    const bs = s.build_stats || {};
    const sp = s.splits || {};
    const base = s.baseline || {};
    const res = state.data.results?.test || null;

    const kpis = [
      { label: "Clean dry laps", val: fmtInt(bs.final_rows), sub: `${fmtInt(bs.total_removed_cleaning)} removed`, ref: "dataset_rows" },
      { label: "Races (session_key)", val: fmtInt(bs.races), sub: `${sp.train?.races ?? 0} / ${sp.val?.races ?? 0} / ${sp.test?.races ?? 0} split`, ref: "dataset_races" },
      { label: "Unique drivers", val: fmtInt(bs.drivers), sub: `${bs.driver_numbers ?? 0} car numbers`, ref: "dataset_drivers" },
      { label: "Seasons", val: (bs.years || []).join(", ") || "—", sub: `${bs.circuits ?? 0} circuits`, ref: "dataset_years" },
      { label: "Baseline val MAE", val: `${fmt(base.val_mae, 4)} s`, sub: `mean = ${fmt(base.train_mean, 4)} s`, ref: "baseline_mae" },
      { label: "Best val MAE", val: `${fmt(s.best_val_mae, 4)} s`, sub: `trial ${s.best_trial_number ?? "—"} · ep ${s.best_epoch ?? "—"}`, ref: "optuna_study" },
      { label: "Test MAE (single use)", val: res ? `${fmt(res.test_mae, 4)} s` : "pending", sub: res ? `${fmt(res.improvement_pct, 2)}% vs baseline` : "run evaluate.py", ref: "test_mae" },
      { label: "Overfitting epoch", val: s.overfitting_epoch ?? "none", sub: "val loss up, train down", ref: "overfitting_epoch" },
    ];

    const splitRows = ["train", "val", "test"].map((k) => ({
      split: k,
      rows: sp[k]?.rows ?? 0,
      pct: sp[k]?.pct_rows ?? 0,
      races: sp[k]?.races ?? 0,
      drivers: sp[k]?.drivers ?? 0,
      years: (sp[k]?.years || []).join(", "),
    }));

    const compSpec = {
      id: "ov_compounds",
      title: "Laps by compound",
      ref: "selector_compound",
      columns: [
        { key: "compound", label: "Compound", ref: "selector_compound" },
        { key: "laps", label: "Clean laps", num: true, ref: "dataset_rows" },
      ],
      rows: Object.entries(bs.compounds || {}).map(([compound, laps]) => ({ compound, laps })),
      method: { summary: "Dry slick lap counts across the cleaned dataset.", formula: "count(laps) grouped by compound" },
      buildConfig: () => {
        const opts = chartDefaults();
        opts.plugins.legend.display = false;
        return {
          type: "bar",
          data: {
            labels: compSpec.rows.map((r) => r.compound),
            datasets: [{
              label: "Laps",
              data: compSpec.rows.map((r) => r.laps),
              backgroundColor: compSpec.rows.map((r) => COMPOUND_COLOR[r.compound] || COLORS.muted),
            }],
          },
          options: opts,
        };
      },
    };

    main.innerHTML = `
      <div class="page-head">
        <h2>F1 Tyre Degradation Lab</h2>
        <p class="muted" data-ref="overview_problem" tabindex="0">
          Predicting fuel-adjusted lap time delta (<code>delta_s</code>) vs each driver's race median using PyTorch, Optuna, and MLflow.
        </p>
        <div class="pills">
          <span class="badge" data-ref="dataset_rows" tabindex="0">rows ${fmtInt(bs.final_rows)}</span>
          <span class="badge warn" data-ref="cleaning_slow" tabindex="0">${fmtInt(bs.total_removed_cleaning)} rows removed</span>
          <span class="badge" data-ref="dataset_races" tabindex="0">${fmtInt(bs.races)} races</span>
          <span class="badge ok" data-ref="mlflow_tracking" tabindex="0">seed ${s.seed ?? 42}</span>
          ${s.best_run_id ? `<span class="badge best" data-ref="mlflow_model_bundle" tabindex="0">best ${esc(s.best_run_id.slice(0, 8))}</span>` : ""}
        </div>
      </div>

      <div class="kpi-grid">
        ${kpis.map((k) => `
          <div class="kpi" data-ref="${esc(k.ref)}" data-val="${esc(k.val)}" tabindex="0">
            <div class="label">${esc(k.label)}</div>
            <div class="value">${esc(k.val)}</div>
            <div class="sub">${esc(k.sub)}</div>
          </div>`).join("")}
      </div>

      <div class="grid">
        ${cardHtml({
          id: "ov_splits", title: "Whole-race splits (no race in two splits)", ref: "group_split", wide: false, hasExpand: false,
          pills: [{ text: "GroupShuffleSplit", ref: "group_split" }],
          body: `
            <div class="split-bar" data-ref="group_split" tabindex="0">
              <div class="split-seg train" style="width:${sp.train?.pct_rows || 70}%">Train ${sp.train?.pct_rows ?? 70}%</div>
              <div class="split-seg val" style="width:${sp.val?.pct_rows || 15}%">Val ${sp.val?.pct_rows ?? 15}%</div>
              <div class="split-seg test" style="width:${sp.test?.pct_rows || 15}%">Test ${sp.test?.pct_rows ?? 15}%</div>
            </div>
            ${renderTableHtml([
              { key: "split", label: "Split", ref: "group_split" },
              { key: "rows", label: "Rows", num: true, ref: "dataset_rows" },
              { key: "pct", label: "%", num: true, render: (v) => `${fmt(v, 1)}%` },
              { key: "races", label: "Races", num: true, ref: "dataset_races" },
              { key: "drivers", label: "Drivers", num: true, ref: "dataset_drivers" },
              { key: "years", label: "Years", ref: "dataset_years" },
            ], splitRows)}
            <div class="formula" data-ref="cleaning_fuel" tabindex="0">adj_time_s = lap_duration + 0.03 * lap_number\ndelta_s    = adj_time_s - driver_median_adj_s</div>`,
        })}
        ${chartCardHtml(compSpec)}
      </div>`;

    registerChartCard(compSpec);
  }

  // ---- TAB 2: Data and model --------------------------------------------------
  function renderDataModel(main) {
    const mi = state.data.modelInfo || {};
    const meta = mi.meta || {};
    const sp = meta.splits || {};
    const trace = mi.batch_trace || null;
    const layers = trace?.layers || [];

    const shapeSpec = {
      id: "dm_shapes",
      title: "Tensor width per layer (one real batch)",
      ref: "batch_trace",
      columns: [
        { key: "index", label: "#", num: true },
        { key: "layer", label: "Layer", ref: "model_arch" },
        { key: "input_shape", label: "Input shape", render: (v) => JSON.stringify(v) },
        { key: "output_shape", label: "Output shape", render: (v) => JSON.stringify(v) },
        { key: "params", label: "Params", num: true, render: (v) => fmtInt(v) },
        { key: "mean", label: "Mean", num: true },
        { key: "std", label: "Std", num: true },
      ],
      rows: layers,
      method: { summary: "Records tensor dimensions and activation summary stats for one real validation batch.", formula: "Linear(in -> out): params = in * out + out" },
      buildConfig: () => {
        const opts = chartDefaults();
        opts.plugins.legend.display = false;
        opts.scales.y.title = { display: true, text: "Feature width", color: COLORS.muted };
        return {
          type: "bar",
          data: {
            labels: layers.map((l) => `${l.index}. ${l.layer}`),
            datasets: [{
              label: "Output width",
              data: layers.map((l) => l.output_shape[1]),
              backgroundColor: layers.map((l, i) => (i === layers.length - 1 ? COLORS.red : COLORS.teal)),
            }],
          },
          options: opts,
        };
      },
    };

    const prepRows = [
      ...(meta.numeric_features || []).map((f) => ({ feature: f, type: "numeric", pipeline: "SimpleImputer(median) + StandardScaler (train only)", ref: "standard_scaler" })),
      ...(meta.categorical_features || []).map((f) => ({ feature: f, type: "categorical", pipeline: "SimpleImputer(most_frequent) + OneHotEncoder(ignore unknown)", ref: "one_hot_encoder" })),
    ];

    main.innerHTML = `
      <div class="page-head">
        <h2>Data &amp; Model Architecture</h2>
        <p class="muted">Race-grouped split, leak-free preprocessing, layer-by-layer batch trace, and Huber loss design.</p>
      </div>
      <div class="grid">
        ${cardHtml({
          id: "dm_split_card", title: "Split & leakage prevention", ref: "group_split", hasExpand: false,
          pills: [{ text: `input_dim ${meta.input_dim ?? "—"}`, ref: "preprocessor" }],
          body: `
            <div class="split-bar" data-ref="group_split" tabindex="0">
              <div class="split-seg train" style="width:${sp.train?.pct_rows || 70}%">Train ${sp.train?.races ?? 0} races</div>
              <div class="split-seg val" style="width:${sp.val?.pct_rows || 15}%">Val ${sp.val?.races ?? 0}</div>
              <div class="split-seg test" style="width:${sp.test?.pct_rows || 15}%">Test ${sp.test?.races ?? 0}</div>
            </div>
            <p class="muted">Asserted disjoint <code>session_key</code> sets before fitting any imputer, scaler, or encoder.</p>
            ${renderTableHtml([
              { key: "feature", label: "Feature" },
              { key: "type", label: "Type" },
              { key: "pipeline", label: "Train-only transform", ref: "preprocessor", wrap: true },
            ], prepRows)}`,
        })}
        ${cardHtml({
          id: "dm_loss", title: "Loss function: HuberLoss (why not MSE or L1?)", ref: "huber_loss", hasExpand: false,
          pills: [{ text: `delta = ${mi.huber_delta ?? 1.0} s`, ref: "huber_loss" }],
          body: `
            <div class="formula" data-ref="huber_loss" tabindex="0">e = y_hat - y\nL(e) = 0.5 * e^2              if |e| &lt;= d\nL(e) = d * (|e| - 0.5 * d)    if |e| &gt; d</div>
            <ul>
              <li><b>Why not MSE?</b> Rare drying-track laps reach <code>delta_s</code> of -26 s or +19 s. Squaring them blows up gradients and skews weights toward outliers.</li>
              <li><b>Why not L1?</b> Linear error resists outliers, but its gradient jumps abruptly between -1 and +1 at zero, slowing fine convergence.</li>
              <li><b>Why Huber?</b> Quadratic and smooth near zero error, linear and robust for extreme residuals beyond 1.0 s.</li>
            </ul>
            <div class="callout" data-ref="dataset_class" tabindex="0">
              <b>Dataset &amp; DataLoaders:</b> <code>LapDataset</code> returns <code>float32</code> tensors; <code>num_workers=0</code>; only train is shuffled.
            </div>`,
        })}
        ${chartCardHtml(shapeSpec, trace ? [{ text: `batch ${trace.batch_size}`, ref: "batch_trace" }, { text: `${fmtInt(trace.total_params)} params`, ref: "model_arch" }] : [])}
        ${cardHtml({
          id: "dm_trace_tbl", title: "One-batch tensor shape trace table", ref: "batch_trace", hasExpand: false,
          body: renderTableHtml([
            { key: "index", label: "#", num: true },
            { key: "layer", label: "Layer", ref: "model_arch" },
            { key: "input_shape", label: "In", render: (v) => JSON.stringify(v) },
            { key: "output_shape", label: "Out", render: (v) => JSON.stringify(v) },
            { key: "params", label: "Params", num: true, render: (v) => fmtInt(v) },
            { key: "min", label: "Min", num: true, render: (v) => fmt(v, 3) },
            { key: "max", label: "Max", num: true, render: (v) => fmt(v, 3) },
          ], layers),
        })}
      </div>`;

    registerChartCard(shapeSpec);
  }

  // ---- TAB 3: Training --------------------------------------------------------
  function getActiveTrainingRun() {
    const tr = state.data.training || {};
    const runId = state.selectedTrialRunId || tr.best_run_id || Object.keys(tr.histories || {})[0];
    const runMeta = (state.data.mlflowRuns?.runs || []).find((r) => r.run_id === runId);
    const hist = (tr.histories || {})[runId] || [];
    return { runId, runMeta, hist };
  }

  function renderTraining(main) {
    const tr = state.data.training || {};
    const { runId, runMeta, hist } = getActiveTrainingRun();
    const bestEpoch = runMeta?.metrics?.best_epoch ?? tr.best_epoch;
    const overfitEpoch = runMeta?.metrics?.overfitting_epoch ?? tr.overfitting_epoch;
    const ab = tr.overfit_ablation || null;

    const lossSpec = {
      id: "tr_loss",
      title: `Train vs Val Huber Loss (${runMeta?.run_name || "best"})`,
      ref: "loss_curve",
      wide: true,
      columns: [
        { key: "epoch", label: "Epoch", num: true },
        { key: "train_loss", label: "Train loss", num: true, ref: "train_loop" },
        { key: "val_loss", label: "Val loss", num: true, ref: "val_eval" },
        { key: "val_mae", label: "Val MAE (s)", num: true, ref: "val_eval" },
        { key: "val_rmse", label: "Val RMSE (s)", num: true, ref: "val_eval" },
        { key: "lr", label: "LR", num: true, ref: "lr_schedule" },
      ],
      rows: hist,
      method: { summary: "Per-epoch HuberLoss for train (with dropout) vs val (eval + no_grad).", formula: "HuberLoss(delta=1.0)" },
      buildConfig: () => {
        const opts = chartDefaults();
        const markers = [];
        if (bestEpoch) markers.push({ value: Number(bestEpoch), color: COLORS.red, label: `Best ep ${bestEpoch}`, dash: [6, 4], yOffset: 0 });
        if (overfitEpoch) markers.push({ value: Number(overfitEpoch), color: COLORS.warn, label: `Overfit ep ${overfitEpoch}`, dash: [2, 3], yOffset: 16 });
        opts.plugins.vLines = { markers };
        opts.scales.x.title = { display: true, text: "Epoch", color: COLORS.muted };
        opts.scales.y.title = { display: true, text: "Huber Loss", color: COLORS.muted };
        return {
          type: "line",
          data: {
            labels: hist.map((h) => h.epoch),
            datasets: [
              { label: "Train loss", data: hist.map((h) => h.train_loss), borderColor: COLORS.teal, backgroundColor: COLORS.teal, tension: 0.15, pointRadius: 2 },
              { label: "Val loss", data: hist.map((h) => h.val_loss), borderColor: COLORS.amber, backgroundColor: COLORS.amber, tension: 0.15, pointRadius: 2 },
            ],
          },
          options: opts,
        };
      },
    };

    const lrSpec = {
      id: "tr_lr",
      title: "Learning rate schedule",
      ref: "lr_schedule",
      columns: [
        { key: "epoch", label: "Epoch", num: true },
        { key: "lr", label: "Learning rate", num: true, ref: "lr_schedule" },
      ],
      rows: hist,
      method: { summary: "ReduceLROnPlateau halves LR after 3 epochs without val_loss improvement.", formula: "lr <- lr * 0.5" },
      buildConfig: () => {
        const opts = chartDefaults();
        opts.plugins.legend.display = false;
        opts.scales.x.title = { display: true, text: "Epoch", color: COLORS.muted };
        opts.scales.y.title = { display: true, text: "LR", color: COLORS.muted };
        return {
          type: "line",
          data: {
            labels: hist.map((h) => h.epoch),
            datasets: [{ label: "LR", data: hist.map((h) => h.lr), borderColor: COLORS.red, stepped: true, pointRadius: 2 }],
          },
          options: opts,
        };
      },
    };

    let abRows = [];
    if (ab?.with_regularization?.history && ab?.without_regularization?.history) {
      const hWith = ab.with_regularization.history;
      const hNo = ab.without_regularization.history;
      abRows = hWith.map((r, i) => ({
        epoch: r.epoch,
        with_reg_val: r.val_loss,
        no_reg_val: hNo[i]?.val_loss ?? null,
        with_reg_train: r.train_loss,
        no_reg_train: hNo[i]?.train_loss ?? null,
      }));
    }

    const abSpec = {
      id: "tr_ablation",
      title: "Regularisation ablation (val loss)",
      ref: "overfit_ablation",
      columns: [
        { key: "epoch", label: "Epoch", num: true },
        { key: "with_reg_val", label: "With reg val", num: true },
        { key: "no_reg_val", label: "No reg val", num: true },
        { key: "with_reg_train", label: "With reg train", num: true },
        { key: "no_reg_train", label: "No reg train", num: true },
      ],
      rows: abRows,
      method: { summary: "Best config trained with vs without dropout & weight decay.", formula: "gap = final_val_loss - final_train_loss" },
      buildConfig: () => {
        const opts = chartDefaults();
        opts.scales.x.title = { display: true, text: "Epoch", color: COLORS.muted };
        opts.scales.y.title = { display: true, text: "Huber Loss", color: COLORS.muted };
        return {
          type: "line",
          data: {
            labels: abRows.map((r) => r.epoch),
            datasets: [
              { label: "With reg (val)", data: abRows.map((r) => r.with_reg_val), borderColor: COLORS.teal, tension: 0.15, pointRadius: 1.5 },
              { label: "No reg (val)", data: abRows.map((r) => r.no_reg_val), borderColor: COLORS.red, tension: 0.15, pointRadius: 1.5 },
            ],
          },
          options: opts,
        };
      },
    };

    main.innerHTML = `
      <div class="page-head">
        <h2>Training Dynamics</h2>
        <p class="muted">Tracks per-epoch training vs validation loss, learning rate schedule, and overfitting for <code>${esc(runMeta?.run_name || runId || "—")}</code>.</p>
        <div class="pills">
          <span class="badge best" data-ref="early_stopping" tabindex="0">best epoch ${bestEpoch ?? "—"}</span>
          <span class="badge warn" data-ref="overfitting_epoch" tabindex="0">overfit epoch ${overfitEpoch ?? "none"}</span>
          <span class="badge" data-ref="val_eval" tabindex="0">val MAE ${fmt(runMeta?.metrics?.best_val_mae, 4)} s</span>
        </div>
      </div>
      <div class="grid">
        ${chartCardHtml(lossSpec)}
        ${chartCardHtml(lrSpec)}
        ${chartCardHtml(abSpec)}
        ${cardHtml({
          id: "tr_table", title: "Per-epoch metrics", ref: "train_loop", wide: true, hasExpand: false,
          body: `
            <div class="toolbar">
              <span class="badge">${fmtInt(hist.length)} epochs</span>
              <button type="button" class="small" id="tr-csv-btn" data-ref="ui_csv">Download CSV</button>
            </div>
            ${renderTableHtml(lossSpec.columns, hist.map((r) => ({
              ...r,
              _rowClass: Number(r.epoch) === Number(bestEpoch) ? "row-best" : "",
              train_loss: fmt(r.train_loss, 5),
              val_loss: fmt(r.val_loss, 5),
              val_mae: fmt(r.val_mae, 5),
              val_rmse: fmt(r.val_rmse, 5),
              lr: Number(r.lr).toExponential(2),
            })))}`,
        })}
      </div>`;

    registerChartCard(lossSpec);
    registerChartCard(lrSpec);
    registerChartCard(abSpec);
    const csvBtn = $("#tr-csv-btn");
    if (csvBtn) csvBtn.onclick = () => downloadCsv(`training_${runMeta?.run_name || "best"}.csv`, lossSpec.columns, hist);
  }

  // ---- TAB 4: Tuning ----------------------------------------------------------
  function renderTuning(main) {
    const tu = state.data.tuning || {};
    const trials = [...(tu.trials || [])];
    const byNum = [...trials].sort((a, b) => a.trial_number - b.trial_number);

    let bestSoFar = Infinity;
    const histRows = byNum.map((t) => {
      if (!t.pruned && t.best_val_mae < bestSoFar) bestSoFar = t.best_val_mae;
      return {
        trial: t.trial_number,
        val_mae: t.best_val_mae,
        best_so_far: Number.isFinite(bestSoFar) ? bestSoFar : null,
        state: t.pruned ? "PRUNED" : "COMPLETE",
      };
    });

    const histSpec = {
      id: "tu_history",
      title: "Trial history & best-so-far val MAE",
      ref: "optuna_study",
      wide: true,
      columns: [
        { key: "trial", label: "Trial", num: true },
        { key: "val_mae", label: "Best val MAE (s)", num: true },
        { key: "best_so_far", label: "Best so far (s)", num: true },
        { key: "state", label: "State", ref: "optuna_pruning" },
      ],
      rows: histRows,
      method: { summary: "Optuna TPE progression minimizing validation MAE.", formula: "best_so_far(k) = min_{i<=k} best_val_mae(i)" },
      buildConfig: () => {
        const opts = chartDefaults();
        opts.scales.x.title = { display: true, text: "Trial #", color: COLORS.muted };
        opts.scales.y.title = { display: true, text: "Val MAE (s)", color: COLORS.muted };
        return {
          type: "line",
          data: {
            labels: histRows.map((r) => r.trial),
            datasets: [
              { label: "Trial val MAE", data: histRows.map((r) => r.val_mae), borderColor: COLORS.muted, backgroundColor: histRows.map((r) => (r.state === "PRUNED" ? COLORS.warn : COLORS.teal)), showLine: false, pointRadius: 5 },
              { label: "Best so far", data: histRows.map((r) => r.best_so_far), borderColor: COLORS.red, borderWidth: 2, pointRadius: 0, stepped: false },
            ],
          },
          options: opts,
        };
      },
    };

    const impRows = Object.entries(tu.param_importances || {}).map(([param, importance]) => ({ param, importance }));
    const impSpec = {
      id: "tu_imp",
      title: "Hyperparameter importance",
      ref: "param_importance",
      columns: [
        { key: "param", label: "Parameter" },
        { key: "importance", label: "Importance", num: true },
      ],
      rows: impRows,
      method: { summary: "fANOVA variance explained by each hyperparameter across completed trials.", formula: "sum(importance) = 1.0" },
      buildConfig: () => {
        const opts = chartDefaults();
        opts.indexAxis = "y";
        opts.plugins.legend.display = false;
        return {
          type: "bar",
          data: {
            labels: impRows.map((r) => r.param),
            datasets: [{ label: "Importance", data: impRows.map((r) => r.importance), backgroundColor: COLORS.teal }],
          },
          options: opts,
        };
      },
    };

    const pruneRows = [
      { state: "Completed", count: tu.trials_completed ?? 0 },
      { state: "Pruned", count: tu.trials_pruned ?? 0 },
    ];
    const pruneSpec = {
      id: "tu_prune",
      title: "Completed vs pruned trials",
      ref: "optuna_pruning",
      columns: [
        { key: "state", label: "State" },
        { key: "count", label: "Trials", num: true },
      ],
      rows: pruneRows,
      method: { summary: "MedianPruner stops trials worse than median prior trials after warmup.", formula: "pruned + completed = total_trials" },
      buildConfig: () => ({
        type: "doughnut",
        data: {
          labels: pruneRows.map((r) => r.state),
          datasets: [{ data: pruneRows.map((r) => r.count), backgroundColor: [COLORS.teal, COLORS.amber], borderColor: COLORS.panel, borderWidth: 2 }],
        },
        options: { responsive: true, maintainAspectRatio: false, animation: false, plugins: { legend: { labels: { color: COLORS.text } } } },
      }),
    };

    const rangeRows = Object.entries(tu.search_space || {}).map(([name, cfg]) => ({
      name,
      type: cfg.type,
      domain: cfg.type === "categorical" ? cfg.choices.join(", ") : `[${cfg.low}, ${cfg.high}]`,
    }));

    const flatTrials = trials.map((t) => ({
      trial_number: t.trial_number,
      state: t.pruned ? "PRUNED" : "COMPLETE",
      best_val_mae: t.best_val_mae,
      best_epoch: t.best_epoch,
      epochs_run: t.epochs_run,
      overfitting_epoch: t.overfitting_epoch ?? "—",
      lr: t.params?.lr,
      n_layers: t.params?.n_layers,
      units: t.params?.units,
      dropout: t.params?.dropout,
      weight_decay: t.params?.weight_decay,
      batch_size: t.params?.batch_size,
      optimizer: t.params?.optimizer,
      _rowClass: t.trial_number === tu.best_trial_number ? "row-best" : (t.pruned ? "row-warn" : ""),
    }));
    flatTrials.sort((a, b) => {
      const k = state.trialSortKey;
      const av = a[k] ?? 0;
      const bv = b[k] ?? 0;
      const cmp = typeof av === "string" ? av.localeCompare(String(bv)) : Number(av) - Number(bv);
      return state.trialSortDir === "asc" ? cmp : -cmp;
    });

    const trialCols = [
      { key: "trial_number", label: "Trial", num: true },
      { key: "state", label: "State", ref: "optuna_pruning" },
      { key: "best_val_mae", label: "Val MAE (s)", num: true, render: (v) => fmt(v, 5), ref: "val_eval" },
      { key: "best_epoch", label: "Best ep", num: true, ref: "early_stopping" },
      { key: "epochs_run", label: "Epochs", num: true },
      { key: "overfitting_epoch", label: "Overfit ep", num: true, ref: "overfitting_epoch" },
      { key: "lr", label: "LR", num: true, render: (v) => (v ? Number(v).toExponential(2) : "—") },
      { key: "n_layers", label: "Layers", num: true },
      { key: "units", label: "Units", num: true },
      { key: "dropout", label: "Dropout", num: true, render: (v) => fmt(v, 3) },
      { key: "weight_decay", label: "WD", num: true, render: (v) => (v ? Number(v).toExponential(2) : "—") },
      { key: "batch_size", label: "Batch", num: true },
      { key: "optimizer", label: "Opt" },
    ];

    main.innerHTML = `
      <div class="page-head">
        <h2>Optuna Hyperparameter Tuning</h2>
        <p class="muted">TPESampler (seed 42) + MedianPruner minimizing validation MAE over ${tu.trials_requested ?? 0} trials.</p>
        <div class="pills">
          <span class="badge">${tu.trials_completed ?? 0} completed</span>
          <span class="badge warn" data-ref="optuna_pruning" tabindex="0">${tu.trials_pruned ?? 0} pruned</span>
          <span class="badge best" data-ref="optuna_study" tabindex="0">best trial #${tu.best_trial_number ?? "—"} (${fmt(tu.best_val_mae, 4)} s)</span>
        </div>
      </div>
      <div class="grid">
        ${chartCardHtml(histSpec)}
        ${chartCardHtml(impSpec)}
        ${chartCardHtml(pruneSpec)}
        ${cardHtml({
          id: "tu_ranges", title: "Search space ranges", ref: "optuna_search_space", wide: true, hasExpand: false,
          body: renderTableHtml([
            { key: "name", label: "Hyperparameter", ref: "optuna_search_space" },
            { key: "type", label: "Sampling" },
            { key: "domain", label: "Range / choices" },
          ], rangeRows),
        })}
        ${cardHtml({
          id: "tu_table", title: "Sorted trial table (click headers to sort)", ref: "optuna_study", wide: true, hasExpand: false,
          body: renderTableHtml(trialCols, flatTrials, { onSort: true, sortKey: state.trialSortKey, sortDir: state.trialSortDir }),
        })}
      </div>`;

    registerChartCard(histSpec);
    registerChartCard(impSpec);
    registerChartCard(pruneSpec);
    main.querySelectorAll("th[data-sort]").forEach((th) => {
      th.onclick = () => {
        const k = th.dataset.sort;
        if (state.trialSortKey === k) state.trialSortDir = state.trialSortDir === "asc" ? "desc" : "asc";
        else { state.trialSortKey = k; state.trialSortDir = "asc"; }
        renderTuning(main);
      };
    });
  }

  // ---- TAB 5: MLflow runs -----------------------------------------------------
  function renderMlflow(main) {
    const mf = state.data.mlflowRuns || { runs: [] };
    let rows = [...(mf.runs || [])];

    if (state.mlflowFilterKind !== "all") {
      rows = rows.filter((r) => r.run_kind === state.mlflowFilterKind);
    }
    if (state.mlflowSearch.trim()) {
      const q = state.mlflowSearch.trim().toLowerCase();
      rows = rows.filter((r) => `${r.run_name} ${r.run_id} ${r.run_kind} ${JSON.stringify(r.params)}`.toLowerCase().includes(q));
    }

    const metricVal = (r, key) => {
      if (key === "run_name" || key === "run_kind" || key === "state") return r[key] || "";
      if (key === "duration_s") return r.duration_s ?? -1;
      return r.metrics?.[key] ?? Number.POSITIVE_INFINITY;
    };
    rows.sort((a, b) => {
      const av = metricVal(a, state.mlflowSortKey);
      const bv = metricVal(b, state.mlflowSortKey);
      const cmp = typeof av === "string" ? av.localeCompare(String(bv)) : Number(av) - Number(bv);
      return state.mlflowSortDir === "asc" ? cmp : -cmp;
    });

    const displayRows = rows.map((r) => ({
      cmp: r.run_id,
      run_name: r.run_name,
      run_id: r.run_id,
      run_kind: r.run_kind,
      state: r.state,
      best_val_mae: r.metrics?.best_val_mae,
      test_mae: r.metrics?.test_mae,
      best_epoch: r.metrics?.best_epoch,
      lr: r.params?.lr,
      units: r.params?.units,
      optimizer: r.params?.optimizer || "—",
      artifacts: (r.artifacts || []).length,
      duration_s: r.duration_s,
      _rowClass: r.is_best_trial ? "row-best" : (r.state === "PRUNED" ? "row-warn" : ""),
    }));

    const cols = [
      { key: "cmp", label: "Cmp", render: (id) => `<input type="checkbox" data-cmp="${esc(id)}" ${state.compareIds.has(id) ? "checked" : ""} aria-label="Compare run">` },
      { key: "run_name", label: "Run name", ref: "mlflow_tracking" },
      { key: "run_id", label: "Run ID", render: (v) => `<code>${esc(String(v).slice(0, 8))}</code>` },
      { key: "run_kind", label: "Kind" },
      { key: "state", label: "State" },
      { key: "best_val_mae", label: "Val MAE", num: true, render: (v) => (v !== undefined ? fmt(v, 5) : "—") },
      { key: "test_mae", label: "Test MAE", num: true, render: (v) => (v !== undefined ? fmt(v, 5) : "—") },
      { key: "best_epoch", label: "Best ep", num: true, render: (v) => (v !== undefined ? Math.round(v) : "—") },
      { key: "lr", label: "LR", num: true, render: (v) => (v ? Number(v).toExponential(2) : "—") },
      { key: "units", label: "Units", num: true, render: (v) => v ?? "—" },
      { key: "optimizer", label: "Opt" },
      { key: "artifacts", label: "Files", num: true, ref: "mlflow_model_bundle" },
      { key: "duration_s", label: "Dur (s)", num: true, render: (v) => (v !== null ? fmt(v, 1) : "—") },
    ];

    const compared = (mf.runs || []).filter((r) => state.compareIds.has(r.run_id));
    const bestRun = (mf.runs || []).find((r) => r.is_best_trial);

    main.innerHTML = `
      <div class="page-head">
        <h2>MLflow Runs &amp; Artifacts</h2>
        <p class="muted">Browse, filter, sort, and compare all tracked runs and artifacts in <code>${esc(mf.experiment || "f1-tyre-degradation")}</code> (<code>${esc(mf.tracking_uri || "sqlite:///mlflow.db")}</code>).</p>
        <div class="formula" data-ref="mlflow_tracking" tabindex="0">${esc(mf.mlflow_ui_cmd || "mlflow ui --backend-store-uri sqlite:///mlflow.db")}</div>
      </div>

      <div class="card wide" style="margin-bottom:14px;">
        <header><h2 data-ref="mlflow_tracking" tabindex="0">All tracked runs (${fmtInt(rows.length)} / ${fmtInt(mf.total_runs || 0)})</h2></header>
        <div class="toolbar">
          <select id="mf-kind" aria-label="Filter by run kind">
            <option value="all" ${state.mlflowFilterKind === "all" ? "selected" : ""}>All kinds</option>
            <option value="optuna_trial" ${state.mlflowFilterKind === "optuna_trial" ? "selected" : ""}>Optuna trials</option>
            <option value="overfit_ablation" ${state.mlflowFilterKind === "overfit_ablation" ? "selected" : ""}>Overfit ablation</option>
            <option value="study_parent" ${state.mlflowFilterKind === "study_parent" ? "selected" : ""}>Study parent</option>
            <option value="final_test" ${state.mlflowFilterKind === "final_test" ? "selected" : ""}>Final test</option>
          </select>
          <input id="mf-search" type="search" placeholder="Search name, id, params..." value="${esc(state.mlflowSearch)}">
          <button type="button" class="small" id="mf-clear-cmp">Clear compare (${compared.length})</button>
        </div>
        ${renderTableHtml(cols, displayRows, { onSort: true, sortKey: state.mlflowSortKey, sortDir: state.mlflowSortDir })}
      </div>

      ${compared.length >= 2 ? `
        <div class="card wide" style="margin-bottom:14px;">
          <header><h2>Side-by-side compare (${compared.length} runs)</h2></header>
          <div class="compare-grid">
            ${compared.map((r) => `
              <div class="callout">
                <strong>${esc(r.run_name)}</strong> <span class="badge">${esc(r.run_kind)}</span>
                <div class="muted" style="font-size:11px;"><code>${esc(r.run_id)}</code></div>
                <h3>Metrics</h3>
                <pre class="pin-code">${esc(JSON.stringify(r.metrics, null, 2))}</pre>
                <h3>Params</h3>
                <pre class="pin-code">${esc(JSON.stringify(r.params, null, 2))}</pre>
              </div>`).join("")}
          </div>
        </div>` : ""}

      <div class="card wide">
        <header>
          <h2 data-ref="mlflow_model_bundle" tabindex="0">Best run artifacts</h2>
          ${bestRun ? `<span class="badge best">${esc(bestRun.run_id.slice(0, 8))}</span>` : ""}
        </header>
        ${bestRun ? `<p class="muted">Artifact URI: <code>${esc(bestRun.artifact_uri)}</code></p>` : ""}
        ${renderTableHtml([
          { key: "path", label: "Artifact path", ref: "mlflow_model_bundle" },
          { key: "size_bytes", label: "Size (bytes)", num: true, render: (v) => fmtInt(v) },
        ], bestRun?.artifacts || [])}
      </div>`;

    $("#mf-kind").onchange = (e) => { state.mlflowFilterKind = e.target.value; renderMlflow(main); };
    $("#mf-search").oninput = (e) => { state.mlflowSearch = e.target.value; renderMlflow(main); };
    $("#mf-clear-cmp").onclick = () => { state.compareIds.clear(); renderMlflow(main); };
    main.querySelectorAll("input[data-cmp]").forEach((cb) => {
      cb.onchange = () => {
        if (cb.checked) state.compareIds.add(cb.dataset.cmp);
        else state.compareIds.delete(cb.dataset.cmp);
        renderMlflow(main);
      };
    });
    main.querySelectorAll("th[data-sort]").forEach((th) => {
      th.onclick = () => {
        const k = th.dataset.sort;
        if (state.mlflowSortKey === k) state.mlflowSortDir = state.mlflowSortDir === "asc" ? "desc" : "asc";
        else { state.mlflowSortKey = k; state.mlflowSortDir = "asc"; }
        renderMlflow(main);
      };
    });
  }

  // ---- TAB 6: Results ---------------------------------------------------------
  function renderResults(main) {
    const r = state.data.results?.test || null;
    const ab = state.data.results?.overfit_ablation || null;
    if (!r) {
      main.innerHTML = `<div class="empty">Test evaluation has not been run yet. Run <code>python -m src.evaluate</code> then <code>python -m src.export_results</code>.</div>`;
      return;
    }

    const scatterRows = (r.scatter_sample || []).filter((pt) => state.compoundFilter === "ALL" || pt.compound === state.compoundFilter);

    const cmpSpec = {
      id: "res_compare",
      title: "Baseline vs Best Model (Test Set)",
      ref: "improvement_pct",
      columns: [
        { key: "metric", label: "Metric" },
        { key: "baseline", label: "Mean baseline (s)", num: true, ref: "baseline_mae" },
        { key: "model", label: "Best TyreMLP (s)", num: true, ref: "test_mae" },
      ],
      rows: [
        { metric: "MAE (s)", baseline: r.baseline_test_mae, model: r.test_mae },
        { metric: "RMSE (s)", baseline: r.baseline_test_rmse, model: r.test_rmse },
      ],
      method: { summary: "Single-use test evaluation comparing mean baseline against best MLflow model.", formula: "improvement = (baseline_MAE - test_MAE) / baseline_MAE * 100" },
      buildConfig: () => {
        const opts = chartDefaults();
        return {
          type: "bar",
          data: {
            labels: ["MAE (s)", "RMSE (s)"],
            datasets: [
              { label: "Mean baseline", data: [r.baseline_test_mae, r.baseline_test_rmse], backgroundColor: COLORS.muted },
              { label: "Best TyreMLP", data: [r.test_mae, r.test_rmse], backgroundColor: COLORS.red },
            ],
          },
          options: opts,
        };
      },
    };

    const scatterSpec = {
      id: "res_scatter",
      title: `Predicted vs Actual (${state.compoundFilter})`,
      ref: "pred_vs_actual",
      columns: [
        { key: "actual", label: "Actual delta_s", num: true },
        { key: "predicted", label: "Predicted delta_s", num: true },
        { key: "residual", label: "Residual", num: true },
        { key: "compound", label: "Compound" },
        { key: "tyre_age", label: "Tyre age", num: true },
      ],
      rows: scatterRows,
      method: { summary: "Sample of held-out test laps plotted against the y=x diagonal.", formula: "residual = predicted - actual" },
      buildConfig: () => {
        const opts = chartDefaults();
        opts.scales.x.type = "linear";
        opts.scales.x.title = { display: true, text: "Actual delta_s (s)", color: COLORS.muted };
        opts.scales.y.title = { display: true, text: "Predicted delta_s (s)", color: COLORS.muted };
        const lo = -3.0, hi = 4.0;
        return {
          type: "scatter",
          data: {
            datasets: [
              { label: "Test sample", data: scatterRows.map((p) => ({ x: p.actual, y: p.predicted })), backgroundColor: COLORS.teal, pointRadius: 2.5 },
              { label: "y = x", type: "line", data: [{ x: lo, y: lo }, { x: hi, y: hi }], borderColor: COLORS.red, borderDash: [5, 4], pointRadius: 0 },
            ],
          },
          options: opts,
        };
      },
    };

    const histSpec = {
      id: "res_resid",
      title: "Residual histogram (pred - actual)",
      ref: "residual_hist",
      columns: [
        { key: "label", label: "Bin start (s)" },
        { key: "bin_end", label: "Bin end (s)", num: true },
        { key: "count", label: "Laps", num: true },
      ],
      rows: r.residual_histogram || [],
      method: { summary: "Error distribution clipped to 0.5th–99.5th percentiles.", formula: "e = y_hat - y" },
      buildConfig: () => {
        const opts = chartDefaults();
        opts.plugins.legend.display = false;
        return {
          type: "bar",
          data: {
            labels: (r.residual_histogram || []).map((b) => b.label),
            datasets: [{ label: "Count", data: (r.residual_histogram || []).map((b) => b.count), backgroundColor: COLORS.amber }],
          },
          options: opts,
        };
      },
    };

    const ageSpec = {
      id: "res_age",
      title: "Test MAE by tyre age bin",
      ref: "error_by_age",
      columns: [
        { key: "age_bin", label: "Tyre age bin" },
        { key: "n", label: "Laps", num: true },
        { key: "mae", label: "MAE (s)", num: true },
        { key: "rmse", label: "RMSE (s)", num: true },
        { key: "mean_bias", label: "Bias (s)", num: true },
      ],
      rows: r.by_age_bin || [],
      method: { summary: "Test error grouped by tyre age bucket.", formula: "MAE_bin = mean(|e| | age in bin)" },
      buildConfig: () => {
        const opts = chartDefaults();
        opts.plugins.legend.display = false;
        return {
          type: "bar",
          data: {
            labels: (r.by_age_bin || []).map((b) => b.age_bin),
            datasets: [{ label: "MAE (s)", data: (r.by_age_bin || []).map((b) => b.mae), backgroundColor: COLORS.teal }],
          },
          options: opts,
        };
      },
    };

    main.innerHTML = `
      <div class="page-head">
        <h2>Held-Out Test Results</h2>
        <p class="muted">Single-use evaluation run <code>${esc(r.final_test_run_id)}</code> across ${fmtInt(r.test_rows)} laps (${r.test_races} unseen races).</p>
        <div class="pills">
          <span class="badge ok" data-ref="test_guard" tabindex="0">single-use guard active</span>
          <span class="badge best" data-ref="improvement_pct" tabindex="0">${fmt(r.improvement_pct, 2)}% better than baseline</span>
        </div>
      </div>

      <div class="kpi-grid">
        <div class="kpi" data-ref="test_mae" data-val="${fmt(r.test_mae, 4)} s" tabindex="0"><div class="label">Test MAE</div><div class="value">${fmt(r.test_mae, 4)} s</div><div class="sub">baseline ${fmt(r.baseline_test_mae, 4)} s</div></div>
        <div class="kpi" data-ref="test_rmse" data-val="${fmt(r.test_rmse, 4)} s" tabindex="0"><div class="label">Test RMSE</div><div class="value">${fmt(r.test_rmse, 4)} s</div><div class="sub">baseline ${fmt(r.baseline_test_rmse, 4)} s</div></div>
        <div class="kpi" data-ref="improvement_pct" data-val="${fmt(r.improvement_pct, 2)}%" tabindex="0"><div class="label">MAE Improvement</div><div class="value">${fmt(r.improvement_pct, 2)}%</div><div class="sub">vs training mean</div></div>
        <div class="kpi" data-ref="huber_loss" data-val="${fmt(r.test_huber_loss, 4)}" tabindex="0"><div class="label">Test Huber Loss</div><div class="value">${fmt(r.test_huber_loss, 4)}</div><div class="sub">delta = 1.0 s</div></div>
      </div>

      <div class="grid">
        ${chartCardHtml(cmpSpec)}
        ${chartCardHtml(scatterSpec)}
        ${chartCardHtml(histSpec)}
        ${chartCardHtml(ageSpec)}
        ${cardHtml({
          id: "res_comp_tbl", title: "Error by compound", ref: "error_by_compound", hasExpand: false,
          body: renderTableHtml([
            { key: "compound", label: "Compound", ref: "selector_compound" },
            { key: "n", label: "Laps", num: true },
            { key: "mae", label: "MAE (s)", num: true, render: (v) => fmt(v, 4) },
            { key: "rmse", label: "RMSE (s)", num: true, render: (v) => fmt(v, 4) },
            { key: "mean_bias", label: "Mean bias (s)", num: true, render: (v) => fmt(v, 4) },
          ], r.by_compound || []),
        })}
        ${cardHtml({
          id: "res_overfit_card", title: "Overfitting finding & regularisation fix", ref: "overfit_ablation", hasExpand: false,
          body: ab ? `
            <div class="callout">
              <b>With regularisation</b> (dropout=${fmt(ab.with_regularization?.dropout, 3)}, wd=${Number(ab.with_regularization?.weight_decay || 0).toExponential(2)}):
              val MAE = <b>${fmt(ab.with_regularization?.best_val_mae, 4)} s</b>,
              generalization gap = <b>${fmt(ab.with_regularization?.generalization_gap, 4)}</b>,
              overfit epoch = ${ab.with_regularization?.overfitting_epoch ?? "none"}.
            </div>
            <div class="callout warn">
              <b>Without regularisation</b> (dropout=0, wd=0):
              val MAE = <b>${fmt(ab.without_regularization?.best_val_mae, 4)} s</b>,
              generalization gap = <b>${fmt(ab.without_regularization?.generalization_gap, 4)}</b>,
              overfit epoch = ${ab.without_regularization?.overfitting_epoch ?? "none"}.
            </div>
          ` : `<p class="muted">Ablation summary not yet exported.</p>`,
        })}
      </div>`;

    registerChartCard(cmpSpec);
    registerChartCard(scatterSpec);
    registerChartCard(histSpec);
    registerChartCard(ageSpec);
  }

  function validateLapInputJs(payload, modelExport) {
    if (!payload || typeof payload !== "object" || Array.isArray(payload)) {
      throw new Error("Input must be a JSON object.");
    }
    const bounds = modelExport?.bounds || {
      tyre_age: [1, 70],
      lap_number: [1, 100],
      track_temperature: [-5.0, 80.0],
      air_temperature: [-5.0, 60.0],
      humidity: [0.0, 100.0],
    };
    const dryCompounds = modelExport?.dry_compounds || ["SOFT", "MEDIUM", "HARD"];
    const cleaned = {};

    for (const col of ["tyre_age", "lap_number", "track_temperature", "air_temperature", "humidity"]) {
      const raw = payload[col];
      if (raw === undefined || raw === null || raw === "") {
        throw new Error(`Missing required numeric field '${col}'.`);
      }
      const val = Number(raw);
      if (typeof raw === "boolean" || Number.isNaN(val)) {
        throw new Error(`Field '${col}' must be a number, got ${JSON.stringify(raw)}.`);
      }
      if (!Number.isFinite(val)) {
        throw new Error(`Field '${col}' must be finite (got ${val}).`);
      }
      const [lo, hi] = bounds[col];
      if (val < lo || val > hi) {
        throw new Error(`Field '${col}'=${val} is outside valid physical range [${lo}, ${hi}].`);
      }
      if (col === "tyre_age" || col === "lap_number") {
        if (Math.abs(val - Math.round(val)) > 1e-9) {
          throw new Error(`Field '${col}' must be a whole integer (got ${val}).`);
        }
        cleaned[col] = Math.round(val);
      } else {
        cleaned[col] = val;
      }
    }

    const compound = String(payload.compound ?? "").trim().toUpperCase();
    if (!dryCompounds.includes(compound)) {
      throw new Error(`Field 'compound' must be one of ${JSON.stringify(dryCompounds)}, got ${JSON.stringify(payload.compound)}.`);
    }
    cleaned.compound = compound;

    const circuit = String(payload.circuit ?? "").trim();
    if (!circuit) {
      throw new Error("Field 'circuit' must be a non-empty string.");
    }
    cleaned.circuit = circuit;
    return cleaned;
  }

  function predictInBrowser(payload, modelExport) {
    if (!modelExport || !modelExport.layers) {
      throw new Error("Browser model export (data/model_export.json) is not available.");
    }
    const cleaned = validateLapInputJs(payload, modelExport);
    const vec = [];

    for (const num of modelExport.numeric || []) {
      const raw = cleaned[num.name];
      const v = (raw === undefined || raw === null || Number.isNaN(Number(raw))) ? num.median : Number(raw);
      vec.push((v - num.mean) / num.scale);
    }

    for (const cat of modelExport.categorical || []) {
      const raw = cleaned[cat.name];
      const v = (raw === undefined || raw === null || String(raw).trim() === "") ? cat.fill_value : String(raw);
      for (const category of cat.categories) {
        vec.push(v === category ? 1.0 : 0.0);
      }
    }

    let cur = vec;
    for (const layer of modelExport.layers) {
      if (layer.type === "Linear") {
        const next = new Array(layer.out_features);
        for (let i = 0; i < layer.out_features; i++) {
          let sum = layer.bias[i];
          const wRow = layer.weight[i];
          for (let j = 0; j < layer.in_features; j++) {
            sum += wRow[j] * cur[j];
          }
          next[i] = sum;
        }
        cur = next;
      } else if (layer.type === "ReLU") {
        for (let i = 0; i < cur.length; i++) {
          if (cur[i] < 0) cur[i] = 0;
        }
      }
    }

    return {
      predicted_delta_s: Number(cur[0].toFixed(4)),
      run_id: modelExport.run_id,
      input: cleaned,
      in_browser: true,
      note: "Predicted fuel-adjusted lap time delta vs driver median (s). What-if estimate, not a race forecast.",
    };
  }

  // ---- TAB 7: Predict ---------------------------------------------------------
  function initPredictFormDefaults() {
    if (state.predictForm) return;
    const dc = state.data.degradation || {};
    const circuits = dc.circuits || [];
    const def = dc.defaults || { lap_number: 25, track_temperature: 34.0, air_temperature: 24.0, humidity: 48.0 };
    state.predictForm = {
      tyre_age: 12,
      lap_number: def.lap_number,
      track_temperature: def.track_temperature,
      air_temperature: def.air_temperature,
      humidity: def.humidity,
      compound: "MEDIUM",
      circuit: state.selectedCircuit || circuits[0] || "Bahrain",
    };
  }

  function formatInputsSummary(inp) {
    if (!inp) return "";
    return `tyre age ${inp.tyre_age}, lap ${inp.lap_number}, track ${inp.track_temperature}, air ${inp.air_temperature}, humidity ${inp.humidity}, ${inp.compound}, ${inp.circuit}`;
  }

  function renderPredictOutputHtml() {
    if (state.lastPredictError) {
      return `<div class="predict-out err"><b>Validation / Server Error:</b> ${esc(state.lastPredictError)}</div>`;
    }
    if (state.lastPredictResult) {
      const r = state.lastPredictResult;
      const staleHtml = state.predictDirty
        ? `<div id="predict-stale-note" class="badge warn" style="margin-top:6px;">inputs changed, press Predict</div>`
        : `<div id="predict-stale-note" hidden></div>`;
      return `<div class="predict-out">
           <div class="muted">Predicted delta_s (what-if, not a forecast)</div>
           <div class="big">${fmt(r.predicted_delta_s, 4)} s</div>
           <div class="muted" id="predict-inputs-used">${esc(formatInputsSummary(r.input))}</div>
           <div class="muted">Run <code>${esc(r.run_id)}</code> · ${esc(r.note)}</div>
           ${r.in_browser ? `<div style="margin-top:6px;"><span class="badge ok" data-ref="browser_predict_note" tabindex="0">computed in your browser</span></div>` : ""}
           ${staleHtml}
         </div>`;
    }
    return `<div class="predict-out muted">Submit the form above to predict <code>delta_s</code>. ${state.apiLive ? "Live server connected." : "Static mode: predictions run directly in your browser."}</div>`;
  }

  function renderPredict(main) {
    initPredictFormDefaults();
    const dc = state.data.degradation || {};
    const circuits = dc.circuits || [];
    const pf = state.predictForm;
    const activeCircuit = pf.circuit || state.selectedCircuit || circuits[0] || "Bahrain";
    const curveRows = (dc.curves || {})[activeCircuit] || [];
    const ages = Array.from(new Set(curveRows.map((c) => c.tyre_age))).sort((a, b) => a - b);

    const curveSpec = {
      id: "pred_curve",
      title: `What-if degradation curve — ${activeCircuit} (not a forecast)`,
      ref: "degradation_curve",
      wide: true,
      columns: [
        { key: "compound", label: "Compound" },
        { key: "tyre_age", label: "Tyre age", num: true },
        { key: "predicted_delta_s", label: "Predicted delta_s (s)", num: true },
      ],
      rows: curveRows.filter((r) => state.compoundFilter === "ALL" || r.compound === state.compoundFilter),
      method: { summary: "Holds lap_number and weather fixed while sweeping tyre_age 1..35.", formula: "curve(c, age) = model(c, age, lap=25, median_weather)", notes: ["What-if sensitivity view only — NOT a race strategy forecast."] },
      buildConfig: () => {
        const opts = chartDefaults();
        opts.scales.x.title = { display: true, text: "Tyre age (laps)", color: COLORS.muted };
        opts.scales.y.title = { display: true, text: "Predicted delta_s (s)", color: COLORS.muted };
        const comps = state.compoundFilter === "ALL" ? ["SOFT", "MEDIUM", "HARD"] : [state.compoundFilter];
        return {
          type: "line",
          data: {
            labels: ages,
            datasets: comps.map((c) => ({
              label: `${c} (what-if)`,
              data: ages.map((a) => curveRows.find((r) => r.compound === c && r.tyre_age === a)?.predicted_delta_s ?? null),
              borderColor: COMPOUND_COLOR[c],
              backgroundColor: COMPOUND_COLOR[c],
              tension: 0.2,
              pointRadius: 2,
            })),
          },
          options: opts,
        };
      },
    };

    const outHtml = `<div id="predict-result-box">${renderPredictOutputHtml()}</div>`;

    main.innerHTML = `
      <div class="page-head">
        <h2>Predict One Lap (What-If)</h2>
        <p class="muted">Calls <code>POST /api/predict</code> backed by the best MLflow PyTorch model. Values are sensitivity estimates, not forecasts.</p>
      </div>
      <div class="grid">
        ${cardHtml({
          id: "pred_form_card", title: "Lap input form", ref: "predict_form", wide: true, hasExpand: false,
          pills: [{ text: state.apiLive ? "live /api/predict" : "static mode", kind: state.apiLive ? "ok" : "warn", ref: "api_predict" }],
          body: `
            <form id="predict-form">
              <div class="form-grid">
                <div class="field"><label for="f-age" data-ref="cleaning_tyre_age" tabindex="0">Tyre age (1-70)</label><input id="f-age" name="tyre_age" type="number" value="${esc(pf.tyre_age)}" data-ref="predict_input_validation"></div>
                <div class="field"><label for="f-lap" data-ref="cleaning_fuel" tabindex="0">Lap number (1-100)</label><input id="f-lap" name="lap_number" type="number" value="${esc(pf.lap_number)}" data-ref="predict_input_validation"></div>
                <div class="field"><label for="f-track" data-ref="cleaning_weather" tabindex="0">Track temp (C)</label><input id="f-track" name="track_temperature" type="number" step="0.1" value="${esc(pf.track_temperature)}" data-ref="predict_input_validation"></div>
                <div class="field"><label for="f-air" data-ref="cleaning_weather" tabindex="0">Air temp (C)</label><input id="f-air" name="air_temperature" type="number" step="0.1" value="${esc(pf.air_temperature)}" data-ref="predict_input_validation"></div>
                <div class="field"><label for="f-hum" data-ref="cleaning_weather" tabindex="0">Humidity (%)</label><input id="f-hum" name="humidity" type="number" step="0.1" value="${esc(pf.humidity)}" data-ref="predict_input_validation"></div>
                <div class="field"><label for="f-comp" data-ref="selector_compound" tabindex="0">Compound</label>
                  <select id="f-comp" name="compound" data-ref="predict_input_validation">
                    <option value="SOFT" ${pf.compound === "SOFT" ? "selected" : ""}>SOFT</option>
                    <option value="MEDIUM" ${pf.compound === "MEDIUM" ? "selected" : ""}>MEDIUM</option>
                    <option value="HARD" ${pf.compound === "HARD" ? "selected" : ""}>HARD</option>
                  </select>
                </div>
                <div class="field"><label for="f-circ" data-ref="selector_circuit" tabindex="0">Circuit</label>
                  <select id="f-circ" name="circuit" data-ref="predict_input_validation">
                    ${circuits.map((c) => `<option value="${esc(c)}" ${c === activeCircuit ? "selected" : ""}>${esc(c)}</option>`).join("")}
                  </select>
                </div>
              </div>
              <button type="submit" class="primary" data-ref="api_predict">Predict delta_s</button>
              <button type="button" id="bad-input-btn" data-ref="predict_input_validation">Test invalid input (422)</button>
            </form>
            ${outHtml}`,
        })}
        ${chartCardHtml(curveSpec, [{ text: "what-if, not a forecast", kind: "warn", ref: "degradation_curve" }])}
      </div>`;

    registerChartCard(curveSpec);

    const markDirty = () => {
      state.predictForm = {
        tyre_age: $("#f-age").value,
        lap_number: $("#f-lap").value,
        track_temperature: $("#f-track").value,
        air_temperature: $("#f-air").value,
        humidity: $("#f-hum").value,
        compound: $("#f-comp").value,
        circuit: $("#f-circ").value,
      };
      if (state.lastPredictResult) {
        state.predictDirty = true;
        const stale = $("#predict-stale-note");
        if (stale) {
          stale.className = "badge warn";
          stale.style.marginTop = "6px";
          stale.textContent = "inputs changed, press Predict";
          stale.hidden = false;
        }
      }
    };

    ["#f-age", "#f-lap", "#f-track", "#f-air", "#f-hum", "#f-comp"].forEach((sel) => {
      const el = $(sel);
      if (el) el.addEventListener("input", markDirty);
    });

    const submitPayload = async (payload) => {
      state.lastPredictError = null;
      state.lastPredictResult = null;
      state.predictDirty = false;
      let useBrowserFallback = false;
      try {
        const res = await fetch("/api/predict", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        });
        if (res.status === 404 || res.status === 405 || res.status === 501) {
          useBrowserFallback = true;
        } else {
          const json = await res.json();
          if (!res.ok) state.lastPredictError = `HTTP ${res.status}: ${json.error || "Request failed"}`;
          else state.lastPredictResult = json;
        }
      } catch (_err) {
        useBrowserFallback = true;
      }

      if (useBrowserFallback) {
        try {
          state.lastPredictResult = predictInBrowser(payload, state.data.modelExport);
        } catch (valErr) {
          state.lastPredictError = valErr.message;
        }
      }
      // Update only the result box so form inputs are never overwritten
      const box = $("#predict-result-box");
      if (box) box.innerHTML = renderPredictOutputHtml();
    };

    $("#predict-form").onsubmit = (e) => {
      e.preventDefault();
      const fd = new FormData(e.target);
      submitPayload({
        tyre_age: Number(fd.get("tyre_age")),
        lap_number: Number(fd.get("lap_number")),
        track_temperature: Number(fd.get("track_temperature")),
        air_temperature: Number(fd.get("air_temperature")),
        humidity: Number(fd.get("humidity")),
        compound: String(fd.get("compound")),
        circuit: String(fd.get("circuit")),
      });
    };
    $("#bad-input-btn").onclick = () => submitPayload({ tyre_age: -5, lap_number: 25, track_temperature: 30, air_temperature: 22, humidity: 50, compound: "WET", circuit: activeCircuit });
    $("#f-circ").onchange = (e) => {
      markDirty();
      state.selectedCircuit = e.target.value;
      const topCirc = $("#sel-circuit");
      if (topCirc) topCirc.value = state.selectedCircuit;
      renderPredict(main);
    };
  }

  // ---- TAB 8: Explain (8 Viva Q&A) --------------------------------------------
  function renderExplain(main) {
    const qas = state.data.explain?.questions || [];
    main.innerHTML = `
      <div class="page-head">
        <h2>Viva Explanations (Real Project Numbers)</h2>
        <p class="muted" data-ref="explain_viva" tabindex="0">All 8 answers are populated automatically from exported JSON files and linked to live AST source locations.</p>
      </div>
      <div class="qa-list">
        ${qas.map((q) => {
          const ev = (q.evidence || []).map((item) => (typeof item === "string" ? item : JSON.stringify(item))).join("\n");
          return `
            <article class="qa-card" data-ref="${esc(q.ref_id)}" tabindex="0">
              <h3><span class="qa-num">Q${q.id}</span>${esc(q.question)}</h3>
              <p>${esc(q.answer)}</p>
              ${ev ? `<pre class="qa-evidence">${esc(ev)}</pre>` : ""}
            </article>`;
        }).join("")}
      </div>`;
  }

  // ---- TAB 9: Data quality ----------------------------------------------------
  function renderQuality(main) {
    const dq = state.data.dataQuality || {};
    const ruleRows = Object.entries(dq.removed_per_rule || {}).map(([rule, count]) => ({ rule, count }));
    const missingRows = Object.entries(dq.missing_values || {}).map(([column, count]) => ({ column, count }));
    const valRows = Object.entries(dq.validation_rules || {}).map(([rule, count]) => ({ rule, count }));

    const ruleSpec = {
      id: "dq_rules",
      title: "Rows removed per cleaning rule",
      ref: "cleaning_slow",
      columns: [
        { key: "rule", label: "Cleaning rule" },
        { key: "count", label: "Rows removed", num: true },
      ],
      rows: ruleRows,
      method: { summary: "Sequential cleaning rules: each dropped lap is counted once under the first rule it fails.", formula: "validated = sum(removed_per_rule) + final_rows" },
      buildConfig: () => {
        const opts = chartDefaults();
        opts.indexAxis = "y";
        opts.plugins.legend.display = false;
        return {
          type: "bar",
          data: {
            labels: ruleRows.map((r) => r.rule),
            datasets: [{ label: "Removed", data: ruleRows.map((r) => r.count), backgroundColor: COLORS.amber }],
          },
          options: opts,
        };
      },
    };

    main.innerHTML = `
      <div class="page-head">
        <h2>Data Quality &amp; Accounting</h2>
        <p class="muted">Complete row accounting from <code>data/f1.db</code> through validation, cleaning, and dry-lap filtering.</p>
        <div class="pills">
          <span class="badge" data-ref="dataset_rows" tabindex="0">received ${fmtInt(dq.db_laps_received)}</span>
          <span class="badge warn">validation rejected ${fmtInt(dq.db_laps_rejected_validation)}</span>
          <span class="badge warn" data-ref="cleaning_slow" tabindex="0">cleaning removed ${fmtInt(dq.total_removed_cleaning)}</span>
          <span class="badge ok" data-ref="dataset_rows" tabindex="0">used ${fmtInt(dq.final_rows)}</span>
        </div>
      </div>
      <div class="grid">
        ${chartCardHtml(ruleSpec, [{ text: `${fmtInt(dq.total_removed_cleaning)} removed`, kind: "warn", ref: "cleaning_slow" }])}
        ${cardHtml({
          id: "dq_tbl", title: "Cleaning rules breakdown", ref: "cleaning_fuel", hasExpand: false,
          body: renderTableHtml([
            { key: "rule", label: "Rule" },
            { key: "count", label: "Rows removed", num: true, render: (v) => fmtInt(v) },
          ], ruleRows),
        })}
        ${cardHtml({
          id: "dq_val_tbl", title: "DB Pydantic validation rejections", ref: "dataset_rows", hasExpand: false,
          body: renderTableHtml([
            { key: "rule", label: "Rule" },
            { key: "count", label: "Rows", num: true, render: (v) => fmtInt(v) },
          ], valRows),
        })}
        ${cardHtml({
          id: "dq_miss_tbl", title: "Remaining missing values (median-imputed on train)", ref: "cleaning_weather", hasExpand: false,
          body: renderTableHtml([
            { key: "column", label: "Column" },
            { key: "count", label: "Missing rows", num: true, render: (v) => fmtInt(v) },
          ], missingRows),
        })}
      </div>`;

    registerChartCard(ruleSpec);
  }

  // ---- TAB 10: Update (Local-only) --------------------------------------------
  function renderUpdate(main) {
    const isLocalHost = location.hostname === "localhost" || location.hostname === "127.0.0.1";
    const upd = state.data.updateStatus;
    const canRun = isLocalHost && upd && !upd.error;

    if (!canRun) {
      main.innerHTML = `
        <div class="page-head">
          <h2>Local Pipeline Update</h2>
          <p class="muted" data-ref="update_pipeline" tabindex="0">Updates run on the local server only.</p>
        </div>
        <div class="callout warn" data-ref="update_pipeline" tabindex="0">
          Updates run on the local server only. Start <code>python -m src.server</code> on <code>127.0.0.1</code> to trigger <code>scripts/update_all.ps1</code>.
        </div>`;
      return;
    }

    const summary = upd.last_summary;
    main.innerHTML = `
      <div class="page-head">
        <h2>Local Pipeline Update</h2>
        <p class="muted" data-ref="update_pipeline" tabindex="0">Runs Project 1's OpenF1 loader, rebuilds the dataset, retunes 30 trials, evaluates once, and exports JSONs.</p>
        <div class="pills">
          <span class="badge ${upd.running ? "warn" : "ok"}" data-ref="update_status" tabindex="0">${upd.running ? "running" : "idle"}</span>
          <span class="badge" data-ref="update_status" tabindex="0">step: ${esc(upd.current_step)}</span>
          ${upd.cooldown_remaining_s > 0 ? `<span class="badge warn">cooldown ${upd.cooldown_remaining_s}s</span>` : ""}
        </div>
      </div>
      <div class="card wide">
        <header><h2 data-ref="update_button" tabindex="0">Run scripts/update_all.ps1</h2></header>
        <div class="toolbar">
          ${upd.requires_key ? `<input id="upd-key" type="password" placeholder="UPDATE_KEY password" data-ref="update_button">` : ""}
          <button type="button" class="primary" id="upd-run-btn" ${upd.running ? "disabled" : ""} data-ref="update_button">
            ${upd.running ? "Update running..." : "Run Update"}
          </button>
          <button type="button" class="small" id="upd-refresh-btn" data-ref="update_status">Refresh status</button>
        </div>
        ${state.updateError ? `<div class="predict-out err">${esc(state.updateError)}</div>` : ""}
        ${summary ? `
          <div class="callout">
            <b>Last run:</b> exit=${summary.exit_code} · old test MAE=${fmt(summary.old_test_mae, 4)} s · new test MAE=${fmt(summary.new_test_mae, 4)} s
          </div>` : ""}
        <h3>Log tail</h3>
        <pre class="pin-code" data-ref="update_status" tabindex="0">${esc((upd.log_tail || []).join("\n") || "No log output yet.")}</pre>
      </div>`;

    $("#upd-run-btn").onclick = async () => {
      state.updateError = null;
      const keyEl = $("#upd-key");
      const headers = { "Content-Type": "application/json" };
      if (keyEl && keyEl.value) headers["X-Update-Key"] = keyEl.value;
      try {
        const res = await fetch("/api/update", { method: "POST", headers, body: JSON.stringify({}) });
        const json = await res.json();
        if (!res.ok) state.updateError = `HTTP ${res.status}: ${json.error || "Failed"}`;
        else state.data.updateStatus = json.status;
      } catch (err) {
        state.updateError = err.message;
      }
      renderUpdate(main);
    };
    $("#upd-refresh-btn").onclick = async () => {
      state.data.updateStatus = await fetchJson("/api/update/status", null);
      renderUpdate(main);
    };
  }

  // ---- tab rendering & boot ---------------------------------------------------
  function setActiveTab(tabId) {
    state.tab = tabId;
    renderTabs();
    renderCurrentTab();
  }

  function renderTabs() {
    const nav = $("#tabs");
    nav.innerHTML = TABS.map((t) =>
      `<button type="button" role="tab" aria-selected="${state.tab === t.id}" class="${state.tab === t.id ? "on" : ""}" data-tab="${t.id}">${esc(t.label)}</button>`
    ).join("");
    nav.querySelectorAll("button[data-tab]").forEach((btn) => {
      btn.onclick = () => setActiveTab(btn.dataset.tab);
    });
  }

  function renderCurrentTab() {
    destroyPageCharts();
    hideTooltip();
    const main = $("#main");
    if (state.tab === "overview") renderOverview(main);
    else if (state.tab === "data_model") renderDataModel(main);
    else if (state.tab === "training") renderTraining(main);
    else if (state.tab === "tuning") renderTuning(main);
    else if (state.tab === "mlflow") renderMlflow(main);
    else if (state.tab === "results") renderResults(main);
    else if (state.tab === "predict") renderPredict(main);
    else if (state.tab === "explain") renderExplain(main);
    else if (state.tab === "quality") renderQuality(main);
    else if (state.tab === "update") renderUpdate(main);
  }

  function populateSelectors() {
    const selTrial = $("#sel-trial");
    const runs = (state.data.mlflowRuns?.runs || []).filter((r) => state.data.training?.histories?.[r.run_id]);
    const bestId = state.data.training?.best_run_id || "";
    selTrial.innerHTML = runs.map((r) => {
      const label = `${r.run_name}${r.run_id === bestId ? " (best)" : ""}${r.state === "PRUNED" ? " [pruned]" : ""}`;
      return `<option value="${esc(r.run_id)}" ${r.run_id === bestId ? "selected" : ""}>${esc(label)}</option>`;
    }).join("") || `<option value="">Best trial</option>`;
    state.selectedTrialRunId = bestId;
    selTrial.onchange = () => {
      state.selectedTrialRunId = selTrial.value;
      if (state.tab !== "training") {
        state.tab = "training";
        renderTabs();
      }
      renderCurrentTab();
    };

    const selComp = $("#sel-compound");
    selComp.onchange = () => {
      state.compoundFilter = selComp.value;
      if (state.tab === "results" || state.tab === "predict") {
        renderCurrentTab();
      } else {
        state.tab = "results";
        renderTabs();
        renderCurrentTab();
      }
    };

    const selCirc = $("#sel-circuit");
    const circuits = state.data.degradation?.circuits || [];
    state.selectedCircuit = circuits[0] || "";
    selCirc.innerHTML = circuits.map((c) => `<option value="${esc(c)}">${esc(c)}</option>`).join("") || `<option value="">Circuit</option>`;
    selCirc.onchange = () => {
      state.selectedCircuit = selCirc.value;
      if (state.tab !== "predict") {
        state.tab = "predict";
        renderTabs();
      }
      renderCurrentTab();
    };
  }

  async function fetchJson(path, fallback = null) {
    try {
      const res = await fetch(path, { cache: "no-store" });
      if (!res.ok) return fallback;
      return await res.json();
    } catch {
      return fallback;
    }
  }

  async function boot() {
    bindExplanations();
    const [summary, dataQuality, modelInfo, training, tuning, mlflowRuns, results, degradation, explain, codeMap, modelExport, status, updateStatus] =
      await Promise.all([
        fetchJson("data/summary.json", {}),
        fetchJson("data/data_quality.json", {}),
        fetchJson("data/model_info.json", {}),
        fetchJson("data/training.json", {}),
        fetchJson("data/tuning.json", {}),
        fetchJson("data/mlflow_runs.json", {}),
        fetchJson("data/results.json", {}),
        fetchJson("data/degradation_curves.json", {}),
        fetchJson("data/explain.json", {}),
        fetchJson("data/code_map.json", { glossary: {} }),
        fetchJson("data/model_export.json", null),
        fetchJson("/api/status", null),
        fetchJson("/api/update/status", null),
      ]);

    state.data = { summary, dataQuality, modelInfo, training, tuning, mlflowRuns, results, degradation, explain, codeMap, modelExport, updateStatus };
    if (status && status.ok) {
      state.apiLive = true;
      state.apiModelAvailable = !!status.model_available;
      const badge = $("#server-status");
      badge.textContent = status.model_available ? "live api · model ready" : "live api · no model";
      badge.className = status.model_available ? "badge ok" : "badge warn";
    }

    populateSelectors();
    renderTabs();
    renderCurrentTab();
  }

  boot();
})();
