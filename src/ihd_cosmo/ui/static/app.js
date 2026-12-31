(() => {
  "use strict";

  const BASE = typeof window.IHD_COSMO_BASE === "string" ? window.IHD_COSMO_BASE : "";
  const apiUrl = (path) => `${BASE}${path}`;

  const state = {
    theme: "dark",
    branch: "theory-planck",
    datasetSource: { kind: "builtin", name: "desi_dr2_bao", label: "desi_dr2_bao (builtin)", meta: "" },
    uploads: [],
    selectedFile: null,
    activePlotKind: "residuals",
    activePlotPayload: null,
    lastFit: null,
    lastScript: "",
    lastScriptFilename: "reproduce.py",
    catalogLoaded: false,
    cambAvailable: false,
  };

  const $ = (id) => document.getElementById(id);

  function setHidden(el, hidden) {
    if (!el) return;
    el.classList.toggle("hidden", Boolean(hidden));
  }

  function showError(el, err) {
    if (!el) return;
    if (!err) {
      el.textContent = "";
      setHidden(el, true);
      return;
    }
    const label = err.error_type ? `[${err.error_type}] ` : "";
    el.textContent = `${label}${err.message || err.error || String(err)}`;
    setHidden(el, false);
  }

  function fmtNum(val, digits = 6) {
    if (val === null || val === undefined || Number.isNaN(Number(val))) return "-";
    const num = Number(val);
    if (!Number.isFinite(num)) return String(val);
    if (num !== 0 && (Math.abs(num) >= 1e5 || Math.abs(num) < 1e-4)) {
      return num.toExponential(4);
    }
    return Number(num.toPrecision(digits)).toString();
  }

  function triggerDownloadBlob(blob, filename) {
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  function downloadBase64(b64, mime, filename) {
    const bin = atob(b64);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) {
      bytes[i] = bin.charCodeAt(i);
    }
    triggerDownloadBlob(new Blob([bytes], { type: mime }), filename);
  }

  async function apiGet(path) {
    const resp = await fetch(apiUrl(path), { headers: { Accept: "application/json" } });
    const data = await resp.json().catch(() => ({ error: `HTTP ${resp.status}`, error_type: "HTTPError" }));
    if (!resp.ok) {
      const err = new Error(data.error || `HTTP ${resp.status}`);
      err.error_type = data.error_type || "HTTPError";
      err.payload = data;
      throw err;
    }
    return data;
  }

  async function apiPost(path, bodyObj) {
    const resp = await fetch(apiUrl(path), {
      method: "POST",
      headers: { "Content-Type": "application/json", Accept: "application/json" },
      body: JSON.stringify(bodyObj),
    });
    const data = await resp.json().catch(() => ({ error: `HTTP ${resp.status}`, error_type: "HTTPError" }));
    if (!resp.ok) {
      const err = new Error(data.error || `HTTP ${resp.status}`);
      err.error_type = data.error_type || "HTTPError";
      err.payload = data;
      throw err;
    }
    return data;
  }

  function buildSpecPayload() {
    const payload = {
      branch: state.branch,
      anchor: $("fit-anchor").value,
      backend: $("fit-backend").value,
      profile_nuisance: $("fit-profile").checked,
      legacy_audit: $("fit-legacy").checked,
      compare: Array.from(document.querySelectorAll(".cmp-cb:checked")).map((cb) => cb.value),
    };
    if (state.datasetSource.kind === "builtin") {
      payload.builtin = state.datasetSource.name;
    } else {
      payload.upload_id = state.datasetSource.upload_id;
    }
    const optMap = [
      ["fit-fixed-h0", "fixed_H0"],
      ["fit-fixed-rd", "fixed_r_d"],
      ["fit-fixed-wb", "fixed_omega_b"],
      ["fit-fixed-s8", "fixed_sigma8_0"],
    ];
    for (const [elId, key] of optMap) {
      const raw = $(elId).value.trim();
      if (raw !== "") payload[key] = Number(raw);
    }
    return payload;
  }

  function updateActiveDatasetUI() {
    $("active-dataset-label").textContent = state.datasetSource.label;
    $("active-dataset-meta").textContent = state.datasetSource.meta ? ` · ${state.datasetSource.meta}` : "";
    $("fit-dataset-name").textContent = state.datasetSource.label;
    updateExportSummary();
    document.querySelectorAll(".dataset-card").forEach((card) => {
      const match =
        (card.dataset.kind === "builtin" &&
          state.datasetSource.kind === "builtin" &&
          card.dataset.id === state.datasetSource.name) ||
        (card.dataset.kind === "upload" &&
          state.datasetSource.kind === "upload" &&
          card.dataset.id === state.datasetSource.upload_id);
      card.classList.toggle("selected", match);
    });
  }

  function updateExportSummary() {
    const p = buildSpecPayload();
    const lines = [
      `dataset : ${p.builtin || p.upload_id} (${state.datasetSource.kind})`,
      `branch  : ${p.branch}`,
      `compare : ${p.compare.length ? p.compare.join(", ") : "(none)"}`,
      `anchor  : ${p.anchor}`,
      `backend : ${p.backend}`,
      `profile : ${p.profile_nuisance}`,
      `legacy  : ${p.legacy_audit}`,
      `theme   : ${state.theme}`,
    ];
    $("export-spec-summary").textContent = lines.join("\n");
    $("export-theme-label").textContent = state.theme === "dark" ? "Dark" : "Light";
  }

  function activateTab(tabName) {
    document.querySelectorAll(".tab").forEach((btn) => {
      const active = btn.dataset.tab === tabName;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-selected", active ? "true" : "false");
    });
    document.querySelectorAll(".panel").forEach((panel) => {
      panel.classList.toggle("active", panel.id === `panel-${tabName}`);
    });
    if (tabName === "export") updateExportSummary();
  }

  function applyTheme(theme) {
    state.theme = theme === "light" ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", state.theme);
    $("theme-label").textContent = state.theme === "dark" ? "Dark" : "Light";
    $("theme-icon").textContent = state.theme === "dark" ? "\u263D" : "\u2600";
    updateExportSummary();
    if (state.activePlotPayload && $("panel-fit").classList.contains("active")) {
      renderActivePlot().catch(() => {});
    }
  }

  async function loadHealth() {
    const pill = $("health-pill");
    try {
      const h = await apiGet("/api/v1/health");
      state.cambAvailable = Boolean(h.camb_available);
      const cambOpt = Array.from($("fit-backend").options).find((o) => o.value === "camb-background");
      if (cambOpt) {
        cambOpt.disabled = !state.cambAvailable;
        cambOpt.textContent = state.cambAvailable ? "camb-background" : "camb-background (not installed)";
      }
      const prefixTag = h.base_prefix ? ` · ${h.base_prefix}` : "";
      const cambTag = state.cambAvailable ? "+ CAMB" : "pure-Python";
      pill.textContent = `v${h.version} · ${cambTag} · L=${fmtNum(h.band_constant, 6)}${prefixTag}`;
      pill.className = "pill pill-ok";
    } catch (err) {
      pill.textContent = "Server offline";
      pill.className = "pill pill-fail";
    }
  }

  async function loadExplain() {
    const target = $("explain-target").value || "E_z";
    const zRaw = $("explain-z").value.trim();
    const legacy = $("explain-legacy").checked;
    const qs = new URLSearchParams({
      target,
      branch: state.branch,
      legacy_audit: String(legacy),
    });
    if (zRaw !== "") qs.set("z", zRaw);

    showError($("explain-error"), null);
    try {
      const exp = await apiGet(`/api/v1/explain?${qs.toString()}`);
      if (!state.catalogLoaded && Array.isArray(exp.catalog)) {
        const sel = $("explain-target");
        const prev = sel.value;
        sel.textContent = "";
        exp.catalog.forEach((item) => {
          const opt = document.createElement("option");
          opt.value = item;
          opt.textContent = item;
          sel.appendChild(opt);
        });
        if (exp.catalog.includes(prev)) sel.value = prev;
        state.catalogLoaded = true;
      }

      if (exp.audit_stamp) {
        $("explain-audit").textContent = exp.audit_stamp;
        setHidden($("explain-audit"), false);
      } else {
        setHidden($("explain-audit"), true);
      }

      $("explain-title").textContent = exp.title;
      $("explain-latex").textContent = exp.latex;
      $("explain-meaning").textContent = exp.plain_english;

      const badges = $("explain-badges");
      badges.textContent = "";
      [
        `branch: ${exp.branch}`,
        `rev: ${exp.governing_revision}`,
        `evidence: ${exp.evidence_class} (${exp.maturity})`,
        ...(exp.decision_ids || []).map((d) => d),
      ].forEach((txt) => {
        const span = document.createElement("span");
        span.className = "pill";
        span.textContent = txt;
        badges.appendChild(span);
      });

      const symBody = $("explain-symbols");
      symBody.textContent = "";
      Object.entries(exp.symbols || {}).forEach(([sym, info]) => {
        const tr = document.createElement("tr");
        [sym, info.meaning, info.units, info.branch_role].forEach((cellTxt, idx) => {
          const td = document.createElement("td");
          if (idx === 0) td.className = "mono";
          td.textContent = cellTxt || "";
          tr.appendChild(td);
        });
        symBody.appendChild(tr);
      });

      const traceBody = $("explain-trace");
      traceBody.textContent = "";
      if (exp.trace) {
        Object.entries(exp.trace).forEach(([k, v]) => {
          const tr = document.createElement("tr");
          const tdk = document.createElement("td");
          tdk.className = "mono";
          tdk.textContent = k;
          const tdv = document.createElement("td");
          tdv.className = "mono";
          tdv.textContent = typeof v === "number" ? fmtNum(v, 9) : Array.isArray(v) ? JSON.stringify(v) : String(v);
          tr.appendChild(tdk);
          tr.appendChild(tdv);
          traceBody.appendChild(tr);
        });
      } else {
        const tr = document.createElement("tr");
        const td = document.createElement("td");
        td.colSpan = 2;
        td.className = "muted";
        td.textContent = "Enter a redshift z and click Evaluate to view the numerical trace.";
        tr.appendChild(td);
        traceBody.appendChild(tr);
      }

      const gatesUl = $("explain-gates");
      gatesUl.textContent = "";
      const gates = exp.open_gates || [];
      if (gates.length) {
        gates.forEach((g) => {
          const li = document.createElement("li");
          li.textContent = g;
          gatesUl.appendChild(li);
        });
      } else {
        const li = document.createElement("li");
        li.className = "muted";
        li.textContent = "None (standard comparator).";
        gatesUl.appendChild(li);
      }

      const retUl = $("explain-retire");
      retUl.textContent = "";
      const rets = exp.retirement_notes || [];
      if (rets.length) {
        rets.forEach((r) => {
          const li = document.createElement("li");
          li.textContent = r;
          retUl.appendChild(li);
        });
      } else {
        const li = document.createElement("li");
        li.className = "muted";
        li.textContent = "None.";
        retUl.appendChild(li);
      }
    } catch (err) {
      showError($("explain-error"), err);
    }
  }

  async function loadBuiltins() {
    const listEl = $("builtins-list");
    listEl.textContent = "";
    try {
      const items = await apiGet("/api/v1/builtins");
      items.forEach((item) => {
        const card = document.createElement("div");
        card.className = "dataset-card";
        card.dataset.kind = "builtin";
        card.dataset.id = item.name;

        const top = document.createElement("div");
        top.className = "row-between";
        const title = document.createElement("strong");
        title.className = "mono";
        title.textContent = item.name;

        const badgeWrap = document.createElement("div");
        badgeWrap.className = "badges";
        [item.kind, `Class ${item.evidence_class}`].forEach((b) => {
          const p = document.createElement("span");
          p.className = "pill";
          p.textContent = b;
          badgeWrap.appendChild(p);
        });
        top.appendChild(title);
        top.appendChild(badgeWrap);

        const desc = document.createElement("p");
        desc.className = "small";
        desc.textContent = item.description || "";

        const cite = document.createElement("div");
        cite.className = "muted small mono";
        const shaShort = item.sha256 ? item.sha256.slice(0, 12) : "n/a";
        cite.textContent = `${item.citation || ""} · sha256:${shaShort}`;

        const actions = document.createElement("div");
        actions.className = "actions-end";
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "btn btn-small btn-ghost";
        btn.textContent = "Select Dataset";
        btn.addEventListener("click", () => {
          state.datasetSource = {
            kind: "builtin",
            name: item.name,
            label: `${item.name} (builtin)`,
            meta: `${item.kind} · Class ${item.evidence_class}`,
          };
          updateActiveDatasetUI();
        });
        actions.appendChild(btn);

        card.appendChild(top);
        card.appendChild(desc);
        card.appendChild(cite);
        card.appendChild(actions);
        listEl.appendChild(card);
      });
      updateActiveDatasetUI();
    } catch (err) {
      const p = document.createElement("div");
      p.className = "alert alert-error";
      p.textContent = `Could not load bundled datasets: ${err.message}`;
      listEl.appendChild(p);
    }
  }

  function populateDetectedColumns(cols) {
    const dl = $("detected-cols");
    dl.textContent = "";
    (cols || []).forEach((c) => {
      const opt = document.createElement("option");
      opt.value = c;
      dl.appendChild(opt);
    });
  }

  function renderUploadsHistory() {
    const wrap = $("uploads-history-wrap");
    const listEl = $("uploads-list");
    listEl.textContent = "";
    if (!state.uploads.length) {
      setHidden(wrap, true);
      return;
    }
    setHidden(wrap, false);
    state.uploads.forEach((up) => {
      const card = document.createElement("div");
      card.className = "dataset-card";
      card.dataset.kind = "upload";
      card.dataset.id = up.upload_id;

      const top = document.createElement("div");
      top.className = "row-between";
      const title = document.createElement("strong");
      title.textContent = up.name;
      const pill = document.createElement("span");
      pill.className = "pill";
      pill.textContent = `${up.kind} · N=${up.n_points}`;
      top.appendChild(title);
      top.appendChild(pill);

      const meta = document.createElement("div");
      meta.className = "muted small mono";
      meta.textContent = `${up.filename} · obs: ${(up.observables || []).join(", ")} · z in [${fmtNum(up.z_min, 4)}, ${fmtNum(up.z_max, 4)}]`;

      const actions = document.createElement("div");
      actions.className = "actions-end";
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "btn btn-small btn-ghost";
      btn.textContent = "Select Dataset";
      btn.addEventListener("click", () => {
        state.datasetSource = {
          kind: "upload",
          upload_id: up.upload_id,
          name: up.name,
          label: `${up.name} (uploaded)`,
          meta: `${up.filename} · N=${up.n_points}`,
        };
        updateActiveDatasetUI();
      });
      actions.appendChild(btn);

      card.appendChild(top);
      card.appendChild(meta);
      card.appendChild(actions);
      listEl.appendChild(card);
    });
    updateActiveDatasetUI();
  }

  function handleFilePicked(file) {
    state.selectedFile = file || null;
    if (!file) {
      $("upload-file-label").textContent = "No file selected";
      return;
    }
    $("upload-file-label").textContent = `${file.name} (${file.size} bytes)`;
    const lower = file.name.toLowerCase();
    if (lower.endsWith(".csv") || lower.endsWith(".tsv") || lower.endsWith(".tab")) {
      const reader = new FileReader();
      reader.onload = () => {
        const text = String(reader.result || "");
        const delim = lower.endsWith(".tsv") || lower.endsWith(".tab") ? "\t" : ",";
        const line = text.split(/\r?\n/).find((ln) => ln.trim() && !ln.trim().startsWith("#"));
        if (line) {
          populateDetectedColumns(line.split(delim).map((s) => s.trim()).filter(Boolean));
        }
      };
      reader.readAsText(file.slice(0, 8192));
    }
  }

  function readFileAsBase64(file) {
    return new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onerror = () => reject(new Error("Could not read file."));
      reader.onload = () => {
        const bytes = new Uint8Array(reader.result);
        let binary = "";
        const chunk = 0x8000;
        for (let i = 0; i < bytes.length; i += chunk) {
          binary += String.fromCharCode(...bytes.subarray(i, i + chunk));
        }
        resolve(btoa(binary));
      };
      reader.readAsArrayBuffer(file);
    });
  }

  async function submitUpload() {
    showError($("upload-error"), null);
    setHidden($("upload-success"), true);
    if (!state.selectedFile) {
      showError($("upload-error"), { error_type: "InputError", message: "Choose a dataset file first." });
      return;
    }

    const file = state.selectedFile;
    const lower = file.name.toLowerCase();
    const isBinary = lower.endsWith(".fits") || lower.endsWith(".fit") || lower.endsWith(".fts");
    const payload = {
      filename: file.name,
      kind: $("upload-kind").value,
      hdu: Number($("upload-hdu").value || 1),
    };
    const nameVal = $("upload-name").value.trim();
    if (nameVal) payload.name = nameVal;
    const obsVal = $("upload-observable").value;
    if (obsVal) payload.observable = obsVal;
    const covText = $("upload-cov-text").value.trim();
    if (covText) payload.cov_content = covText;

    const cmap = {};
    [["map-z", "z"], ["map-value", "value"], ["map-sigma", "sigma"], ["map-observable", "observable"]].forEach(([id, k]) => {
      const v = $(id).value.trim();
      if (v) cmap[k] = v;
    });
    if (Object.keys(cmap).length) payload.column_map = cmap;

    try {
      if (isBinary) {
        payload.content_base64 = await readFileAsBase64(file);
      } else {
        payload.content = await file.text();
      }
      const res = await apiPost("/api/v1/upload", payload);
      state.uploads.unshift(res);
      state.datasetSource = {
        kind: "upload",
        upload_id: res.upload_id,
        name: res.name,
        label: `${res.name} (uploaded)`,
        meta: `${res.filename} · N=${res.n_points}`,
      };
      if (Array.isArray(res.columns) && res.columns.length) {
        populateDetectedColumns(res.columns);
      }
      renderUploadsHistory();
      const warnSuffix = res.warnings && res.warnings.length ? ` Warnings: ${res.warnings.join(" | ")}` : "";
      $("upload-success").textContent = `Loaded '${res.name}' (${res.kind}, N=${res.n_points}, observables: ${res.observables.join(", ")}).${warnSuffix}`;
      setHidden($("upload-success"), false);
    } catch (err) {
      if (err.payload && Array.isArray(err.payload.columns)) {
        populateDetectedColumns(err.payload.columns);
      }
      showError($("upload-error"), err);
    }
  }

  async function runFit() {
    showError($("fit-error"), null);
    setHidden($("fit-warnings"), true);
    const btn = $("run-fit-btn");
    btn.disabled = true;
    btn.textContent = "Fitting...";
    try {
      const fit = await apiPost("/api/v1/fit", buildSpecPayload());
      state.lastFit = fit;
      const p = fit.primary;
      $("kpi-chi2").textContent = fmtNum(p.chi2, 6);
      $("kpi-dof").textContent = String(p.dof);
      $("kpi-pval").textContent = p.p_value === null ? "-" : fmtNum(p.p_value, 4);
      $("kpi-aic").textContent = fmtNum(p.aic, 5);
      $("kpi-bic").textContent = fmtNum(p.bic, 5);
      const dchi2 = fit.delta_chi2_vs_lcdm;
      $("kpi-dchi2").textContent = dchi2 === null || dchi2 === undefined ? "-" : `${dchi2 >= 0 ? "+" : ""}${fmtNum(dchi2, 5)}`;

      const warns = p.warnings || [];
      if (warns.length || fit.provenance.audit_stamp) {
        const msgs = [];
        if (fit.provenance.audit_stamp) msgs.push(fit.provenance.audit_stamp);
        msgs.push(...warns);
        $("fit-warnings").textContent = msgs.join(" | ");
        setHidden($("fit-warnings"), false);
      }

      const pBody = $("fit-params-body");
      pBody.textContent = "";
      Object.entries(p.params || {}).forEach(([k, v]) => {
        const tr = document.createElement("tr");
        const iv1 = (p.intervals_1sigma || {})[k];
        const iv2 = (p.intervals_2sigma || {})[k];
        [
          k,
          v === null ? "unanchored" : fmtNum(v, 7),
          iv1 ? `[${fmtNum(iv1[0], 5)}, ${fmtNum(iv1[1], 5)}]` : "-",
          iv2 ? `[${fmtNum(iv2[0], 5)}, ${fmtNum(iv2[1], 5)}]` : "-",
        ].forEach((txt, idx) => {
          const td = document.createElement("td");
          td.className = "mono";
          if (idx === 0) td.style.fontWeight = "600";
          td.textContent = txt;
          tr.appendChild(td);
        });
        pBody.appendChild(tr);
      });

      const cBody = $("fit-compare-body");
      cBody.textContent = "";
      const rows = [p, ...Object.values(fit.comparisons || {})];
      rows.forEach((row, idx) => {
        const tr = document.createElement("tr");
        const d = idx === 0 ? 0.0 : row.chi2 - p.chi2;
        [
          idx === 0 ? `${row.branch} (primary)` : row.branch,
          fmtNum(row.chi2, 6),
          String(row.dof),
          fmtNum(row.aic, 5),
          fmtNum(row.bic, 5),
          idx === 0 ? "0" : `${d >= 0 ? "+" : ""}${fmtNum(d, 5)}`,
        ].forEach((txt, ci) => {
          const td = document.createElement("td");
          if (ci > 0) td.className = "mono";
          td.textContent = txt;
          tr.appendChild(td);
        });
        cBody.appendChild(tr);
      });

      const nuisParts = [`nuisance_mode: ${p.nuisance_mode}`];
      const profEntries = Object.entries(p.profiled_nuisances || {});
      if (profEntries.length) {
        nuisParts.push(`profiled: ${profEntries.map(([k, v]) => `${k}=${fmtNum(v, 6)}`).join(", ")}`);
      }
      const probeEntries = Object.entries(p.per_probe_chi2 || {});
      if (probeEntries.length) {
        nuisParts.push(`per-probe chi2: ${probeEntries.map(([k, v]) => `${k}=${fmtNum(v, 5)}`).join(", ")}`);
      }
      $("fit-nuisances-box").textContent = nuisParts.join("  |  ");
      setHidden($("fit-results"), false);
      updateExportSummary();
    } catch (err) {
      setHidden($("fit-results"), true);
      showError($("fit-error"), err);
    } finally {
      btn.disabled = false;
      btn.textContent = "Run Fit";
    }
  }

  async function renderActivePlot() {
    showError($("plot-error"), null);
    const btn = $("render-plot-btn");
    btn.disabled = true;
    btn.textContent = "Rendering...";
    const stage = $("plot-stage");
    try {
      const payload = {
        ...buildSpecPayload(),
        kind: state.activePlotKind,
        theme: state.theme,
        format: $("plot-format").value,
      };
      const res = await apiPost("/api/v1/plot", payload);
      state.activePlotPayload = res;
      stage.textContent = "";
      const img = document.createElement("img");
      img.alt = `${res.kind} (${res.theme})`;
      img.src = `data:${res.mime};base64,${res.data_base64}`;
      stage.appendChild(img);
      const pv = res.provenance || {};
      $("plot-provenance").textContent = `kind=${res.kind} | theme=${res.theme} | format=${res.format} | branch=${pv.branch} | backend=${pv.backend} | band=${pv.band_constant === null || pv.band_constant === undefined ? "n/a" : fmtNum(pv.band_constant, 6)}`;
      setHidden($("download-active-plot"), false);
    } catch (err) {
      state.activePlotPayload = null;
      setHidden($("download-active-plot"), true);
      showError($("plot-error"), err);
    } finally {
      btn.disabled = false;
      btn.textContent = "Render Plot";
    }
  }

  async function runVerify() {
    showError($("verify-error"), null);
    const btn = $("run-verify-btn");
    btn.disabled = true;
    btn.textContent = "Running...";
    try {
      const report = await apiPost("/api/v1/verify", { suite: $("verify-suite").value });
      const overallEl = $("ver-overall");
      overallEl.textContent = report.overall_status;
      overallEl.style.color = report.overall_status === "PASS" ? "var(--ok-fg)" : "var(--err-fg)";
      $("ver-passed").textContent = String(report.passed_count);
      $("ver-failed").textContent = String(report.failed_count);
      $("ver-skipped").textContent = String(report.skipped_count);

      const tbody = $("verify-body");
      tbody.textContent = "";
      (report.checks || []).forEach((chk) => {
        const tr = document.createElement("tr");
        const tdId = document.createElement("td");
        tdId.className = "mono";
        tdId.textContent = chk.check_id;

        const tdBm = document.createElement("td");
        tdBm.textContent = chk.benchmark;

        const tdSt = document.createElement("td");
        const pill = document.createElement("span");
        pill.className = chk.status === "PASS" ? "pill pill-ok" : chk.status === "FAIL" ? "pill pill-fail" : "pill pill-warn";
        pill.textContent = chk.status;
        tdSt.appendChild(pill);

        const tdBe = document.createElement("td");
        tdBe.className = "mono small";
        tdBe.textContent = chk.backend;

        const tdNotes = document.createElement("td");
        const noteText = document.createElement("div");
        noteText.className = "small";
        noteText.textContent = chk.notes || "";
        tdNotes.appendChild(noteText);
        const det = document.createElement("details");
        const sum = document.createElement("summary");
        sum.textContent = "measured / expected";
        const pre = document.createElement("pre");
        pre.textContent = JSON.stringify({ measured: chk.measured, expected: chk.expected, tolerance: chk.tolerance }, null, 2);
        det.appendChild(sum);
        det.appendChild(pre);
        tdNotes.appendChild(det);

        tr.appendChild(tdId);
        tr.appendChild(tdBm);
        tr.appendChild(tdSt);
        tr.appendChild(tdBe);
        tr.appendChild(tdNotes);
        tbody.appendChild(tr);
      });

      $("verify-env").textContent = JSON.stringify(report.environment || {}, null, 2);
      $("verify-sha").textContent = JSON.stringify(report.input_sha256 || {}, null, 2);
      setHidden($("verify-summary"), false);
      setHidden($("verify-table-wrap"), false);
      setHidden($("verify-prov"), false);
    } catch (err) {
      showError($("verify-error"), err);
    } finally {
      btn.disabled = false;
      btn.textContent = "Run Verification";
    }
  }

  async function generateScript() {
    showError($("export-error"), null);
    const btn = $("gen-script-btn");
    btn.disabled = true;
    try {
      const res = await apiPost("/api/v1/export-script", buildSpecPayload());
      state.lastScript = res.script;
      state.lastScriptFilename = res.filename || "reproduce.py";
      $("export-script-code").textContent = res.script;
      setHidden($("copy-script-btn"), false);
      setHidden($("download-script-btn"), false);
    } catch (err) {
      showError($("export-error"), err);
    } finally {
      btn.disabled = false;
    }
  }

  async function downloadFigure(kind, fmt) {
    showError($("export-fig-error"), null);
    setHidden($("export-fig-status"), true);
    try {
      const res = await apiPost("/api/v1/plot", {
        ...buildSpecPayload(),
        kind,
        theme: state.theme,
        format: fmt,
      });
      downloadBase64(res.data_base64, res.mime, res.filename);
      $("export-fig-status").textContent = `Downloaded ${res.filename}`;
      setHidden($("export-fig-status"), false);
    } catch (err) {
      showError($("export-fig-error"), err);
    }
  }

  function wireEvents() {
    document.querySelectorAll(".tab").forEach((btn) => {
      btn.addEventListener("click", () => activateTab(btn.dataset.tab));
    });

    $("global-branch").addEventListener("change", (ev) => {
      state.branch = ev.target.value;
      updateExportSummary();
      loadExplain();
    });

    $("theme-toggle").addEventListener("click", () => {
      applyTheme(state.theme === "dark" ? "light" : "dark");
    });

    $("explain-refresh").addEventListener("click", loadExplain);
    $("explain-target").addEventListener("change", loadExplain);
    $("explain-legacy").addEventListener("change", loadExplain);
    document.querySelectorAll(".quick-z .chip").forEach((chip) => {
      chip.addEventListener("click", () => {
        $("explain-z").value = chip.dataset.z;
        loadExplain();
      });
    });

    $("copy-latex").addEventListener("click", () => {
      if (navigator.clipboard) {
        navigator.clipboard.writeText($("explain-latex").textContent || "").catch(() => {});
      }
    });

    $("goto-fit-btn").addEventListener("click", () => activateTab("fit"));

    const dz = $("dropzone");
    const fileInput = $("upload-file");
    dz.addEventListener("click", () => fileInput.click());
    dz.addEventListener("keydown", (ev) => {
      if (ev.key === "Enter" || ev.key === " ") {
        ev.preventDefault();
        fileInput.click();
      }
    });
    dz.addEventListener("dragover", (ev) => {
      ev.preventDefault();
      dz.classList.add("dragover");
    });
    dz.addEventListener("dragleave", () => dz.classList.remove("dragover"));
    dz.addEventListener("drop", (ev) => {
      ev.preventDefault();
      dz.classList.remove("dragover");
      if (ev.dataTransfer && ev.dataTransfer.files.length) {
        handleFilePicked(ev.dataTransfer.files[0]);
      }
    });
    fileInput.addEventListener("change", () => {
      if (fileInput.files && fileInput.files.length) {
        handleFilePicked(fileInput.files[0]);
      }
    });
    $("upload-cov-file").addEventListener("change", async (ev) => {
      const f = ev.target.files && ev.target.files[0];
      if (f) $("upload-cov-text").value = await f.text();
    });
    $("upload-submit").addEventListener("click", submitUpload);

    $("run-fit-btn").addEventListener("click", async () => {
      await runFit();
      if (!$("fit-results").classList.contains("hidden")) {
        await renderActivePlot();
      }
    });

    document.querySelectorAll("#plot-kind-tabs .chip").forEach((chip) => {
      chip.addEventListener("click", () => {
        document.querySelectorAll("#plot-kind-tabs .chip").forEach((c) => c.classList.remove("active"));
        chip.classList.add("active");
        state.activePlotKind = chip.dataset.kind;
        renderActivePlot();
      });
    });

    $("render-plot-btn").addEventListener("click", renderActivePlot);
    $("download-active-plot").addEventListener("click", () => {
      const p = state.activePlotPayload;
      if (p) downloadBase64(p.data_base64, p.mime, p.filename);
    });

    $("run-verify-btn").addEventListener("click", runVerify);
    $("gen-script-btn").addEventListener("click", generateScript);
    $("copy-script-btn").addEventListener("click", () => {
      if (navigator.clipboard && state.lastScript) {
        navigator.clipboard.writeText(state.lastScript).catch(() => {});
      }
    });
    $("download-script-btn").addEventListener("click", () => {
      if (state.lastScript) {
        triggerDownloadBlob(new Blob([state.lastScript], { type: "text/x-python" }), state.lastScriptFilename);
      }
    });
    $("download-fit-json").addEventListener("click", async () => {
      showError($("export-fig-error"), null);
      try {
        const fit = state.lastFit || (await apiPost("/api/v1/fit", buildSpecPayload()));
        state.lastFit = fit;
        const ds = fit.spec.dataset_name.replace(/[^A-Za-z0-9._-]+/g, "_");
        triggerDownloadBlob(
          new Blob([JSON.stringify(fit, null, 2) + "\n"], { type: "application/json" }),
          `fit_result_${ds}_${fit.spec.branch}.json`
        );
      } catch (err) {
        showError($("export-fig-error"), err);
      }
    });
    document.querySelectorAll(".dl-fig-btn").forEach((btn) => {
      btn.addEventListener("click", () => downloadFigure(btn.dataset.kind, btn.dataset.fmt));
    });

    window.addEventListener("message", async (event) => {
      if (event.origin !== window.location.origin) return;
      if (event.source !== window.parent) return;
      const msg = event.data;
      if (!msg || typeof msg !== "object" || msg.type !== "ihd-cosmo:load-upload") return;
      const uploadId = typeof msg.upload_id === "string" ? msg.upload_id.trim() : "";
      if (!uploadId) return;
      const entry = {
        upload_id: uploadId,
        name: typeof msg.name === "string" && msg.name ? msg.name : uploadId,
        filename: typeof msg.filename === "string" && msg.filename ? msg.filename : `${uploadId}.csv`,
        kind: typeof msg.kind === "string" && msg.kind ? msg.kind : "GaussianDataset",
        n_points: Number(msg.n_points) || 0,
        observables: Array.isArray(msg.observables) ? msg.observables : [],
        z_min: msg.z_min ?? null,
        z_max: msg.z_max ?? null,
        warnings: Array.isArray(msg.warnings) ? msg.warnings : [],
      };
      state.uploads = [entry, ...state.uploads.filter((u) => u.upload_id !== uploadId)];
      state.datasetSource = {
        kind: "upload",
        upload_id: entry.upload_id,
        name: entry.name,
        label: `${entry.name} (Lakehouse)`,
        meta: `${entry.filename} · N=${entry.n_points}`,
      };
      state.lastFit = null;
      renderUploadsHistory();
      updateActiveDatasetUI();
      if (entry.warnings.length) {
        const warnEl = $("fit-warnings");
        if (warnEl) {
          warnEl.textContent = entry.warnings.join(" | ");
          setHidden(warnEl, false);
        }
      }
      activateTab("fit");
      if (msg.auto_fit !== false) {
        await runFit();
        if (!$("fit-results").classList.contains("hidden")) {
          await renderActivePlot();
        }
      }
    });
  }

  document.addEventListener("DOMContentLoaded", () => {
    wireEvents();
    updateActiveDatasetUI();
    loadHealth();
    loadExplain();
    loadBuiltins();
    if (window.parent && window.parent !== window) {
      window.parent.postMessage({ type: "ihd-cosmo:ready" }, window.location.origin);
    }
  });
})();
