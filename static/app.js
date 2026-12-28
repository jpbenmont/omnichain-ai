/* OmniChain — Demand Forecasting & Inventory Planning Client Controller */

const state = {
  view: "overview",
  overview: null,
  skus: [],
  activeSku: "SKU-POULTRY-1200",
  scenario: { surge: 0, delay: 0, service_level: 0.95, budget_usd: 200000 },
  outlookMetric: "units",
  alertFilter: "all",
  charts: {},
  lastSapPayload: null,
};

const escHtml = (s) =>
  String(s ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");

const fmtNum = (n) => Number(n || 0).toLocaleString("en-US");
const fmtUsd = (n) => {
  const v = Number(n || 0);
  if (Math.abs(v) >= 1_000_000) return `$${(v / 1_000_000).toFixed(2)}M`;
  if (Math.abs(v) >= 1_000) return `$${(v / 1_000).toFixed(1)}K`;
  return `$${v.toFixed(0)}`;
};

function showToast(msg) {
  const el = document.getElementById("toast");
  el.textContent = msg;
  el.classList.add("show");
  clearTimeout(window._toastTimer);
  window._toastTimer = setTimeout(() => el.classList.remove("show"), 3200);
}

const VIEW_META = {
  overview: ["Overview", "Cold-Chain Demand & Working Capital Control Tower"],
  forecast: ["Demand & ML Lab", "Conformal Quantile GBR, 3-Fold CV & Isolation Forest Anomalies"],
  inventory: ["S&OP & Budget", "Dynamic ROP Stress-Test, Live Stock Control & Exact DP Knapsack"],
  data: ["Data Warehouse", "SQLite Rossmann Time-Series & Custom CSV Model Training"],
  sap: ["ERP PO Export", "Schema-compatible BAPI_PO_CREATE1 JSON Export (No Live SAP)"],
};

function switchView(viewName) {
  state.view = viewName;
  document.querySelectorAll(".view").forEach((v) => v.classList.remove("active"));
  document.getElementById(`view-${viewName}`).classList.add("active");
  document.querySelectorAll(".nav-item[data-view]").forEach((b) => {
    b.classList.toggle("active", b.dataset.view === viewName);
  });
  const [title, sub] = VIEW_META[viewName] || ["OmniChain", ""];
  document.getElementById("topbarTitle").textContent = title;
  document.getElementById("topbarSubtitle").textContent = sub;

  if (viewName === "overview") loadOverview();
  if (viewName === "forecast") loadForecastView();
  if (viewName === "inventory") loadInventoryView();
  if (viewName === "data") loadDatasetView();
  if (viewName === "sap") loadSapView();
}

function buildSparkline(values, color, type = "line") {
  if (!values || !values.length) return "";
  const w = 220, h = 28, pad = 2;
  const min = Math.min(...values), max = Math.max(...values);
  const range = max - min || 1;

  if (type === "bar") {
    const gap = 3;
    const bw = Math.max(4, (w - pad * 2) / values.length - gap);
    const bars = values
      .map((v, i) => {
        const bh = Math.max(4, ((v - min) / range) * (h - 6) + 5);
        const x = pad + i * (bw + gap);
        const y = h - bh;
        const opacity = i === values.length - 1 ? 0.95 : 0.35;
        return `<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${bw.toFixed(1)}" height="${bh.toFixed(1)}" rx="2" fill="${color}" fill-opacity="${opacity}"/>`;
      })
      .join("");
    return `<svg viewBox="0 0 ${w} ${h}" width="100%" height="28" preserveAspectRatio="none">${bars}</svg>`;
  }

  const pts = values
    .map((v, i) => {
      const x = pad + (i / Math.max(1, values.length - 1)) * (w - pad * 2);
      const y = h - pad - ((v - min) / range) * (h - pad * 2);
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(" ");
  return `<svg viewBox="0 0 ${w} ${h}" width="100%" height="28" preserveAspectRatio="none"><polyline points="${pts}" fill="none" stroke="${color}" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/></svg>`;
}

/* ==================== VIEW 1: OVERVIEW ==================== */
async function loadOverview() {
  const res = await fetch("/api/overview");
  const data = await res.json();
  state.overview = data;
  state.skus = data.skus;

  const s = data.summary;
  const m = data.metadata || {};

  // Populate SKU selectors
  const fcSel = document.getElementById("fcSkuSelect");
  const dataSel = document.getElementById("dataSkuFilter");
  const prevDataFilter = dataSel.value;
  if (!data.skus.some((k) => k.sku === state.activeSku) && data.skus.length) {
    state.activeSku = data.skus[0].sku;
  }
  fcSel.innerHTML = data.skus
    .map((k) => `<option value="${escHtml(k.sku)}" ${k.sku === state.activeSku ? "selected" : ""}>${escHtml(k.sku)} — ${escHtml(k.category)}</option>`)
    .join("");
  dataSel.innerHTML =
    `<option value="">All SKUs (${data.skus.length})</option>` +
    data.skus.map((k) => `<option value="${escHtml(k.sku)}">${escHtml(k.sku)} — ${escHtml(k.category)}</option>`).join("");
  dataSel.value = prevDataFilter;

  // Sidebar metadata & alerts
  document.getElementById("sideRows").textContent = fmtNum(m.warehouse_rows || 0);
  document.getElementById("sideModels").textContent = `${s.total_skus} GBR`;
  document.getElementById("metaDateSpan").textContent = `${m.date_min || ""} → ${m.date_max || ""}`;

  const badge = document.getElementById("criticalNavBadge");
  const topChip = document.getElementById("topbarAlertChip");
  if (s.critical_skus > 0) {
    badge.textContent = s.critical_skus;
    badge.classList.add("visible");
    topChip.textContent = `${s.critical_skus} Critical SKU${s.critical_skus > 1 ? "s" : ""} · Action Needed`;
    topChip.className = "status-pill";
  } else {
    badge.classList.remove("visible");
    topChip.textContent = `All ${s.total_skus} SKUs Covered`;
    topChip.className = "status-pill ok";
  }

  // 4 KPI Cards
  document.getElementById("kpiDemand30d").textContent = fmtNum(s.next_30d_units_needed);
  document.getElementById("kpiRev30d").textContent = `Est. ${fmtUsd(s.next_30d_revenue_usd)} rev`;
  document.getElementById("kpiAccFooter").textContent = `${s.avg_forecast_wape_pct}% WAPE`;

  document.getElementById("kpiContainers").textContent = fmtNum(s.total_containers_to_order);
  document.getElementById("kpiOrderVal").textContent = `${fmtUsd(s.total_order_value_usd)} PO`;
  document.getElementById("kpiCritTag").textContent = `${s.critical_skus} Critical`;

  document.getElementById("kpiRiskVal").textContent = fmtUsd(s.total_sales_at_risk_usd);
  document.getElementById("kpiCapital").textContent = fmtUsd(s.total_working_capital_usd);
  document.getElementById("kpiWatchTag").textContent = `${s.watch_skus} Watch`;

  document.getElementById("kpiInStock").textContent = `${s.in_stock_rate_pct}%`;
  document.getElementById("kpiHealthy").textContent = `${s.healthy_skus}/${s.total_skus} SKUs`;

  document.getElementById("spark1").innerHTML = buildSparkline(data.skus[0]?.sparkline_14d || [], "#0f4c81", "line");
  document.getElementById("spark2").innerHTML = buildSparkline(data.skus.map((k) => Math.max(0.5, k.recommended_containers)), "#334155", "bar");
  document.getElementById("spark3").innerHTML = buildSparkline(data.skus.map((k) => k.sales_at_risk_usd || 1), "#b91c1c", "bar");
  document.getElementById("spark4").innerHTML = buildSparkline(data.skus.map((k) => k.model_wape_pct), "#047857", "bar");

  renderOverviewOutlookChart(data.demand_outlook);
  renderAbcMatrix(data.skus);
  renderAlerts();
}

function renderOverviewOutlookChart(series) {
  const ctx = document.getElementById("overviewOutlookChart");
  if (state.charts.outlook) state.charts.outlook.destroy();
  const isRev = state.outlookMetric === "revenue";
  const vals = series.map((d) => (isRev ? d.total_revenue_usd : d.total_units));

  state.charts.outlook = new Chart(ctx, {
    type: "bar",
    data: {
      labels: series.map((d) => d.ym),
      datasets: [
        {
          label: isRev ? "Monthly Revenue ($)" : "Monthly Units",
          data: vals,
          backgroundColor: series.map((d) => (d.is_forecast ? "#0f4c81" : "#94a3b8")),
          borderRadius: 4,
          maxBarThickness: 32,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { display: false },
        tooltip: {
          backgroundColor: "#0f172a",
          padding: 10,
          callbacks: {
            label: (c) => {
              const prefix = series[c.dataIndex].is_forecast ? "ML Forecast" : "Historical";
              return `${prefix}: ${isRev ? fmtUsd(c.parsed.y) : `${fmtNum(c.parsed.y)} units`}`;
            },
          },
        },
      },
      scales: {
        x: { grid: { display: false }, ticks: { color: "#64748b", font: { size: 11, family: "JetBrains Mono" } } },
        y: {
          grid: { color: "#f1f5f9" },
          border: { display: false },
          ticks: {
            color: "#64748b",
            font: { size: 11, family: "JetBrains Mono" },
            callback: (v) => (isRev ? fmtUsd(v) : v >= 1000 ? `${(v / 1000).toFixed(0)}k` : v),
          },
        },
      },
    },
  });
}

function renderAbcMatrix(skus) {
  const el = document.getElementById("abcMatrixList");
  el.innerHTML = skus
    .map((s) => {
      const ratio = Math.min(100, Math.round((s.days_of_supply / Math.max(1, s.effective_lead_time_days * 1.3)) * 100));
      const barColor = s.status === "Critical" ? "#b91c1c" : s.status === "Watch" ? "#b45309" : "#047857";
      const cls = s.status === "Critical" ? "badge-critical" : s.status === "Watch" ? "badge-watch" : "badge-healthy";
      return `
        <div class="matrix-row" onclick="openSkuForecast('${escHtml(s.sku)}')">
          <div>
            <div style="display:flex;align-items:center;gap:6px;">
              <span class="matrix-sku">${escHtml(s.sku)}</span>
              <span class="badge badge-neutral">${escHtml(s.abc_xyz)}</span>
            </div>
            <div class="matrix-cat">${escHtml(s.category)} · ${s.days_of_supply}d / ${s.effective_lead_time_days}d lead</div>
            <div class="dos-bar-bg"><div class="dos-bar-fill" style="width:${ratio}%;background:${barColor}"></div></div>
          </div>
          <div style="text-align:right;">
            <span class="badge ${cls}">${escHtml(s.status)}</span>
            <div class="mono" style="font-size:11px;color:var(--text-muted);margin-top:4px;">${s.model_wape_pct}% WAPE</div>
          </div>
        </div>`;
    })
    .join("");
}

function renderAlerts() {
  const list = document.getElementById("overviewAlertsList");
  const all = state.overview?.alerts || [];
  const filtered = state.alertFilter === "all" ? all : all.filter((a) => a.severity === state.alertFilter);

  if (!filtered.length) {
    list.innerHTML = `<div style="padding:14px 0;color:var(--text-muted);font-size:12.5px;">No exceptions for this filter.</div>`;
    return;
  }

  list.innerHTML = filtered
    .map(
      (a) => `
      <div class="alert-row">
        <div class="alert-left">
          <span class="alert-dot ${escHtml(a.severity)}"></span>
          <div>
            <div class="alert-title">${escHtml(a.title)}</div>
            <div class="alert-sub">${escHtml(a.subtitle)}</div>
          </div>
        </div>
        <div class="alert-actions">
          <button class="btn btn-outline btn-sm" onclick="openStockModal('${escHtml(a.sku)}')">Adjust Stock</button>
          <button class="btn btn-dark btn-sm" onclick="openSkuForecast('${escHtml(a.sku)}')">Inspect ML</button>
        </div>
      </div>`
    )
    .join("");
}

function openSkuForecast(sku) {
  if (sku) {
    state.activeSku = sku;
    document.getElementById("fcSkuSelect").value = sku;
  }
  switchView("forecast");
}

/* ==================== VIEW 2: FORECASTING & ML LAB ==================== */
async function loadForecastView() {
  const sku = document.getElementById("fcSkuSelect").value || state.activeSku;
  state.activeSku = sku;
  const horizon = document.getElementById("fcHorizonSelect").value || 90;
  const surge = document.getElementById("fcSurgeSlider").value || 0;

  const res = await fetch(`/api/forecast?sku=${encodeURIComponent(sku)}&horizon=${horizon}&surge=${surge}`);
  const data = await res.json();
  const m = data.metrics;

  document.getElementById("fcAcc").textContent = `${m.wape_pct}%`;
  document.getElementById("fcMape").textContent = `Bias ${m.bias_pct >= 0 ? "+" : ""}${m.bias_pct}% · MAPE ${m.mape}% · MAE ${m.mae}`;
  document.getElementById("fcCvAcc").textContent = m.cv_folds ? `${m.cv_wape_pct}%` : "N/A";
  document.getElementById("fcCvMape").textContent = m.cv_folds ? `${m.cv_folds}-fold expanding CV · Bias ${m.cv_bias_pct >= 0 ? "+" : ""}${m.cv_bias_pct}%` : "Short series (<120d)";
  document.getElementById("fcSkill").textContent = `${m.skill_vs_baseline_pct >= 0 ? "+" : ""}${m.skill_vs_baseline_pct}%`;
  document.getElementById("fcCoverage").textContent = `${m.quantile_coverage_pct}%`;
  document.getElementById("fcTotalUnits").textContent = `MPIW ${m.mpiw} · Pinball95 ${m.pinball_loss_p95}`;
  document.getElementById("fcAvgDaily").textContent = `Avg ${data.avg_daily_demand} / day`;
  document.getElementById("fcRmse").textContent = `RMSE ${m.rmse} · ${m.test_samples}d holdout`;
  document.getElementById("fcChartTitle").textContent = `${data.sku_info?.sku_name || sku} — ${horizon}-Day Conformal Forecast`;

  const hist = data.historical_recent;
  const fc = data.forecast;
  const labels = [...hist.map((d) => d.date), ...fc.map((d) => d.date)];
  const histLine = [...hist.map((d) => d.demand), ...fc.map(() => null)];
  const anomalyPins = [...hist.map((d) => (d.is_anomaly ? d.demand : null)), ...fc.map(() => null)];
  const predLine = [...hist.map((_, i) => (i === hist.length - 1 ? hist[i].demand : null)), ...fc.map((d) => d.predicted_demand)];
  const upperLine = [...hist.map(() => null), ...fc.map((d) => d.upper_bound)];
  const lowerLine = [...hist.map(() => null), ...fc.map((d) => d.lower_bound)];

  if (state.charts.forecastMain) state.charts.forecastMain.destroy();
  state.charts.forecastMain = new Chart(document.getElementById("forecastMainChart"), {
    type: "line",
    data: {
      labels,
      datasets: [
        { label: "Actual (Last 35d)", data: histLine, borderColor: "#0f172a", borderWidth: 2, pointRadius: 0, tension: 0.2 },
        { label: "Isolation Forest Anomaly", data: anomalyPins, borderColor: "#b91c1c", backgroundColor: "#b91c1c", pointRadius: 5, pointStyle: "rectRot", showLine: false },
        { label: "P95 Upper Bound", data: upperLine, borderColor: "transparent", backgroundColor: "rgba(15, 76, 129, 0.12)", fill: "+1", pointRadius: 0, tension: 0.2 },
        { label: "P05 Lower Bound", data: lowerLine, borderColor: "transparent", fill: false, pointRadius: 0, tension: 0.2 },
        { label: "Quantile GBR Forecast", data: predLine, borderColor: "#0f4c81", borderWidth: 2.2, pointRadius: 0, tension: 0.2 },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      interaction: { mode: "index", intersect: false },
      plugins: { legend: { position: "top", labels: { boxWidth: 10, font: { size: 11.5 } } } },
      scales: {
        x: { grid: { display: false }, ticks: { maxTicksLimit: 10, color: "#64748b", font: { size: 11, family: "JetBrains Mono" } } },
        y: { grid: { color: "#f1f5f9" }, border: { display: false }, ticks: { color: "#64748b", font: { size: 11, family: "JetBrains Mono" } } },
      },
    },
  });

  if (state.charts.backtest) state.charts.backtest.destroy();
  state.charts.backtest = new Chart(document.getElementById("backtestChart"), {
    type: "line",
    data: {
      labels: data.backtest.map((d) => d.date),
      datasets: [
        { label: "P95 Band", data: data.backtest.map((d) => d.p95), borderColor: "transparent", backgroundColor: "rgba(148, 163, 184, 0.18)", fill: "+1", pointRadius: 0, tension: 0.2 },
        { label: "P05 Band", data: data.backtest.map((d) => d.p05), borderColor: "transparent", fill: false, pointRadius: 0, tension: 0.2 },
        { label: "Actual Holdout", data: data.backtest.map((d) => d.actual), borderColor: "#0f172a", borderWidth: 1.8, pointRadius: 1.5, tension: 0.2 },
        { label: "GBR Predicted", data: data.backtest.map((d) => d.predicted), borderColor: "#0f4c81", borderDash: [4, 3], borderWidth: 2, pointRadius: 0, tension: 0.2 },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { position: "top", labels: { boxWidth: 10, font: { size: 11 } } } },
      scales: {
        x: { grid: { display: false }, ticks: { maxTicksLimit: 7, color: "#64748b", font: { size: 10.5, family: "JetBrains Mono" } } },
        y: { grid: { color: "#f1f5f9" }, border: { display: false }, ticks: { color: "#64748b", font: { size: 10.5, family: "JetBrains Mono" } } },
      },
    },
  });

  document.getElementById("benchmarkTableBody").innerHTML = data.benchmarks
    .map(
      (b) => `
      <tr style="${b.is_primary ? "background:#eff6ff;font-weight:600;" : ""}">
        <td>${escHtml(b.model)}</td>
        <td class="num mono">${b.wape_pct}%</td>
        <td class="num mono">${b.bias_pct >= 0 ? "+" : ""}${b.bias_pct}%</td>
        <td class="num mono">${b.rmse}</td>
        <td class="num mono">${b.r2}</td>
      </tr>`
    )
    .join("");

  const entries = Object.entries(data.feature_importance).slice(0, 6);
  const maxImp = Math.max(...entries.map(([, v]) => v), 0.01);
  document.getElementById("featureImpList").innerHTML = entries
    .map(
      ([col, val]) => `
      <div class="feat-row">
        <span class="mono" style="font-size:11.5px;color:var(--text-secondary)">${escHtml(col)}</span>
        <div class="feat-bar-bg"><div class="feat-bar-fill" style="width:${(val / maxImp) * 100}%"></div></div>
        <span class="mono num" style="font-size:11.5px;color:var(--text-muted)">${(val * 100).toFixed(1)}%</span>
      </div>`
    )
    .join("");

  const anomalies = data.anomalies || [];
  document.getElementById("fcAnomalyCount").textContent = `${anomalies.length} Flagged`;
  document.getElementById("anomaliesTableBody").innerHTML =
    anomalies
      .slice(0, 12)
      .map(
        (a) => `
      <tr>
        <td class="mono" style="font-weight:600">${escHtml(a.date)}</td>
        <td class="num mono" style="font-weight:600">${a.actual_demand}</td>
        <td class="num mono">${a.expected_baseline}</td>
        <td class="num mono" style="font-weight:600;color:${a.deviation_pct >= 0 ? "var(--accent)" : "var(--danger)"}">${a.deviation_pct >= 0 ? "+" : ""}${a.deviation_pct}%</td>
        <td>${escHtml(a.direction)}</td>
        <td>${escHtml(a.driver)}</td>
        <td><span class="badge ${a.severity === "High" ? "badge-critical" : "badge-watch"}">${escHtml(a.severity)}</span></td>
      </tr>`
      )
      .join("") || `<tr><td colspan="7" style="text-align:center;color:var(--text-muted);">No anomalies detected.</td></tr>`;
}

/* ==================== VIEW 3: S&OP & CFO BUDGET PLANNER ==================== */
async function loadInventoryView() {
  const { surge, delay, service_level } = state.scenario;
  const res = await fetch(`/api/inventory?surge=${surge}&delay=${delay}&service_level=${service_level}`);
  const data = await res.json();
  state.skus = data.skus;

  document.getElementById("invScenarioBadge").textContent =
    `Surge ${surge >= 0 ? "+" : ""}${surge}% · Delay +${delay}d · SLA ${Math.round(service_level * 100)}%`;

  document.getElementById("inventoryTableBody").innerHTML = data.skus
    .map((s) => {
      const cls = s.status === "Critical" ? "badge-critical" : s.status === "Watch" ? "badge-watch" : "badge-healthy";
      return `
        <tr>
          <td style="cursor:pointer" onclick="openSkuForecast('${escHtml(s.sku)}')">
            <div class="mono" style="font-weight:600;color:var(--accent)">${escHtml(s.sku)}</div>
            <div style="font-size:11.5px;color:var(--text-muted)">${escHtml(s.category)} · ${escHtml(s.origin_port)}</div>
          </td>
          <td><span class="badge badge-neutral">${escHtml(s.abc_xyz)}</span></td>
          <td class="num mono">${fmtNum(s.on_hand_units)}</td>
          <td class="num mono">${s.avg_daily_demand}/d</td>
          <td class="num mono">${s.effective_lead_time_days}d</td>
          <td class="num mono">${fmtNum(s.safety_stock)}</td>
          <td class="num mono" style="font-weight:600">${fmtNum(s.reorder_point)}</td>
          <td class="num mono" style="font-weight:600;color:${s.status === "Critical" ? "var(--danger)" : "inherit"}">${s.days_of_supply}d</td>
          <td class="num mono">${s.recommended_containers > 0 ? `${s.recommended_containers} box (${fmtNum(s.recommended_order_units)})` : "—"}</td>
          <td class="num mono">${s.order_value_usd > 0 ? fmtUsd(s.order_value_usd) : "$0"}</td>
          <td><span class="badge ${cls}">${escHtml(s.status)}</span></td>
          <td><button class="btn btn-outline btn-sm" onclick="openStockModal('${escHtml(s.sku)}')">Adjust</button></td>
        </tr>`;
    })
    .join("");

  await loadBudgetOptimization();
}

async function loadBudgetOptimization() {
  const { surge, delay, service_level, budget_usd } = state.scenario;
  const res = await fetch(
    `/api/optimize-budget?budget_usd=${budget_usd}&surge=${surge}&delay=${delay}&service_level=${service_level}`
  );
  const data = await res.json();
  const s = data.summary;

  document.getElementById("budgetSummaryCards").innerHTML = [
    ["Budget Deployed", fmtUsd(s.budget_spent_usd), `${s.budget_utilization_pct}% of ${fmtUsd(s.budget_usd)}`],
    ["Containers Funded", `${s.containers_funded} / ${s.containers_needed}`, `${s.coverage_pct}% demand coverage`],
    ["Revenue Protected", fmtUsd(s.revenue_protected_usd), "at-risk sales safeguarded"],
    ["Capital ROI", `${s.capital_roi_x}x`, "revenue protected per $1"],
  ]
    .map(
      ([lbl, val, sub]) => `
      <div class="kpi-card compact">
        <div class="kpi-label">${lbl}</div>
        <div class="kpi-value mono">${val}</div>
        <div class="kpi-sub">${sub}</div>
      </div>`
    )
    .join("");

  document.getElementById("budgetTableBody").innerHTML = data.allocations
    .map(
      (a) => `
      <tr>
        <td class="mono" style="font-weight:600">${escHtml(a.sku)}</td>
        <td><span class="badge badge-neutral">${escHtml(a.abc_xyz)}</span></td>
        <td><span class="badge ${a.status === "Critical" ? "badge-critical" : a.status === "Watch" ? "badge-watch" : "badge-healthy"}">${escHtml(a.status)}</span></td>
        <td class="num mono">${a.containers_needed}</td>
        <td class="num mono text-ok" style="font-weight:600">${a.containers_funded}</td>
        <td class="num mono" style="color:${a.unfunded_containers > 0 ? "var(--danger)" : "var(--text-muted)"}">${a.unfunded_containers}</td>
        <td class="num mono">${fmtUsd(a.allocated_usd)}</td>
        <td class="num mono" style="font-weight:600">${fmtUsd(a.revenue_protected_usd)}</td>
      </tr>`
    )
    .join("");
}

/* ==================== LIVE STOCK MODAL ==================== */
function openStockModal(sku) {
  const item = state.skus.find((s) => s.sku === sku);
  if (!item) return;
  document.getElementById("editSkuCode").value = item.sku;
  document.getElementById("stockModalTitle").textContent = `Adjust ${item.sku}`;
  document.getElementById("stockModalSub").textContent = `${item.sku_name} · ${item.origin_port}`;
  document.getElementById("editOnHand").value = item.on_hand_units;
  document.getElementById("editLeadTime").value = item.base_lead_time_days;
  document.getElementById("stockModalBackdrop").classList.add("open");
}

function closeStockModal() {
  document.getElementById("stockModalBackdrop").classList.remove("open");
}

document.getElementById("stockEditForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const sku = document.getElementById("editSkuCode").value;
  const on_hand_units = Number(document.getElementById("editOnHand").value);
  const lead_time_days = Number(document.getElementById("editLeadTime").value);

  const res = await fetch(`/api/skus/${encodeURIComponent(sku)}`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ on_hand_units, lead_time_days }),
  });
  const out = await res.json();
  if (!res.ok) {
    showToast(`Error: ${out.detail || "Update failed"}`);
    return;
  }
  closeStockModal();
  showToast(`Updated ${sku} stock to ${fmtNum(on_hand_units)} units (${lead_time_days}d lead)`);
  if (state.view === "inventory") await loadInventoryView();
  else await loadOverview();
});

/* ==================== VIEW 4: DATA WAREHOUSE ==================== */
async function loadDatasetView() {
  const sku = document.getElementById("dataSkuFilter").value;
  const res = await fetch(`/api/dataset?limit=80${sku ? `&sku=${encodeURIComponent(sku)}` : ""}`);
  const data = await res.json();
  const m = data.metadata || {};

  document.getElementById("fullMetadataList").innerHTML = [
    ["Source Dataset", m.source_name || "Rossmann Retail Store Sales"],
    ["Raw Records Scanned", fmtNum(m.raw_total_rows || 0)],
    ["SQLite Warehouse Rows", fmtNum(m.warehouse_rows || 0)],
    ["Active SKUs", m.sku_count || data.skus.length],
    ["Date Range", `${m.date_min || ""} → ${m.date_max || ""}`],
    ["Last Updated (UTC)", m.last_updated_utc || m.ingested_at_utc || "--"],
  ]
    .map(([k, v]) => `<div class="kv-row"><span>${escHtml(k)}</span><strong class="mono">${escHtml(v)}</strong></div>`)
    .join("");

  const customSkus = data.skus.filter((k) => Number(k.source_store_id || 0) === 0);
  document.getElementById("customSkusList").innerHTML = customSkus.length
    ? customSkus
        .map(
          (k) => `
          <div class="kv-row" style="margin-bottom:6px;align-items:center;">
            <span><strong class="mono">${escHtml(k.sku)}</strong> · ${escHtml(k.sku_name)} (${fmtNum(k.record_count)} rows)</span>
            <button class="btn btn-danger-soft btn-sm" onclick="deleteCustomSku('${escHtml(k.sku)}')">Delete</button>
          </div>`
        )
        .join("")
    : `<div style="color:var(--text-muted);font-size:12px;">No custom SKUs uploaded yet. Download the 120d template above to test live ingestion.</div>`;

  document.getElementById("datasetTableBody").innerHTML = data.records
    .map(
      (r) => `
      <tr>
        <td class="mono">${escHtml(r.date)}</td>
        <td class="mono" style="font-weight:600">${escHtml(r.sku)}</td>
        <td>${escHtml(r.category)}</td>
        <td class="num mono">${r.source_store_id || "Custom"}</td>
        <td class="num mono" style="font-weight:600">${r.daily_demand}</td>
        <td class="num mono">${fmtNum(r.raw_sales)}</td>
        <td>${r.is_promo ? '<span class="badge badge-info">Promo</span>' : "—"}</td>
        <td>${r.is_holiday ? '<span class="badge badge-watch">Holiday</span>' : "—"}</td>
      </tr>`
    )
    .join("");
}

async function deleteCustomSku(sku) {
  const res = await fetch(`/api/skus/${encodeURIComponent(sku)}`, { method: "DELETE" });
  if (res.ok) {
    showToast(`Deleted custom SKU ${sku}`);
    await loadOverview();
    await loadDatasetView();
  }
}

/* ==================== VIEW 5: ERP JSON EXPORT ==================== */
async function loadSapView() {
  const { surge, delay, service_level } = state.scenario;
  const res = await fetch(`/api/export-sap?surge=${surge}&delay=${delay}&service_level=${service_level}`);
  const data = await res.json();
  state.lastSapPayload = data;

  const h = data.PO_HEADER || {};
  document.getElementById("sapHeaderSummary").innerHTML = [
    ["BAPI Function", data.BAPI_NAME || "BAPI_PO_CREATE1"],
    ["Company / Org", `${h.COMP_CODE || "OC01"} / ${h.PURCH_ORG || "OC10"}`],
    ["Order Lines", `${data.REPLENISHMENT_LINES_COUNT} SKUs`],
    ["Total Net Value", fmtUsd(h.TOTAL_ORDER_VALUE_USD || 0)],
  ]
    .map(
      ([lbl, val]) => `
      <div class="kpi-card compact">
        <div class="kpi-label">${escHtml(lbl)}</div>
        <div class="kpi-value mono" style="font-size:19px;">${escHtml(val)}</div>
      </div>`
    )
    .join("");

  document.getElementById("sapLineCount").textContent = `${data.REPLENISHMENT_LINES_COUNT} Order Line${data.REPLENISHMENT_LINES_COUNT === 1 ? "" : "s"}`;
  document.getElementById("sapMetaSub").textContent = `Scenario: Surge ${surge}% · Delay +${delay}d · Service Level ${Math.round(service_level * 100)}%`;
  document.getElementById("sapJsonPre").textContent = JSON.stringify(data, null, 2);
}

/* ==================== EVENT WIRING ==================== */
document.querySelectorAll(".nav-item[data-view]").forEach((btn) => {
  btn.addEventListener("click", () => switchView(btn.dataset.view));
});

document.getElementById("outlookMetricToggle").addEventListener("click", (e) => {
  if (!e.target.classList.contains("seg-btn")) return;
  document.querySelectorAll("#outlookMetricToggle .seg-btn").forEach((b) => b.classList.remove("active"));
  e.target.classList.add("active");
  state.outlookMetric = e.target.dataset.metric;
  if (state.overview?.demand_outlook) renderOverviewOutlookChart(state.overview.demand_outlook);
});

document.getElementById("alertFilterTabs").addEventListener("click", (e) => {
  if (!e.target.classList.contains("seg-btn")) return;
  document.querySelectorAll("#alertFilterTabs .seg-btn").forEach((t) => t.classList.remove("active"));
  e.target.classList.add("active");
  state.alertFilter = e.target.dataset.filter;
  renderAlerts();
});

document.getElementById("globalSkuSearch").addEventListener("keydown", (e) => {
  if (e.key !== "Enter") return;
  const q = e.target.value.trim().toLowerCase();
  const match = state.skus.find((s) => s.sku.toLowerCase().includes(q) || s.category.toLowerCase().includes(q));
  if (match) {
    openSkuForecast(match.sku);
    showToast(`Opened forecast for ${match.sku}`);
  } else {
    showToast("No matching SKU found");
  }
});

document.getElementById("fcSkuSelect").addEventListener("change", loadForecastView);
document.getElementById("fcHorizonSelect").addEventListener("change", loadForecastView);
document.getElementById("fcSurgeSlider").addEventListener("input", (e) => {
  document.getElementById("fcSurgeVal").textContent = `${e.target.value}%`;
});
document.getElementById("fcSurgeSlider").addEventListener("change", loadForecastView);

document.getElementById("btnRetrainModel").addEventListener("click", async () => {
  const btn = document.getElementById("btnRetrainModel");
  btn.disabled = true;
  btn.textContent = "Training...";
  try {
    const res = await fetch("/api/retrain", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ sku: state.activeSku }),
    });
    const out = await res.json();
    showToast(`Retrained ${out.sku} — WAPE ${out.metrics.wape_pct}% (CV ${out.metrics.cv_wape_pct}%)`);
    await loadForecastView();
  } finally {
    btn.disabled = false;
    btn.textContent = "Retrain Model";
  }
});

document.getElementById("invSurgeSlider").addEventListener("input", (e) => {
  state.scenario.surge = Number(e.target.value);
  document.getElementById("invSurgeVal").textContent = `${state.scenario.surge}%`;
  loadInventoryView();
});
document.getElementById("invDelaySlider").addEventListener("input", (e) => {
  state.scenario.delay = Number(e.target.value);
  document.getElementById("invDelayVal").textContent = `${state.scenario.delay} days`;
  loadInventoryView();
});
document.getElementById("invServiceSelect").addEventListener("change", (e) => {
  state.scenario.service_level = Number(e.target.value);
  loadInventoryView();
});
document.getElementById("btnResetScenario").addEventListener("click", () => {
  state.scenario = { surge: 0, delay: 0, service_level: 0.95, budget_usd: 200000 };
  document.getElementById("invSurgeSlider").value = 0;
  document.getElementById("invDelaySlider").value = 0;
  document.getElementById("invServiceSelect").value = "0.95";
  document.getElementById("budgetCapSlider").value = 200000;
  document.getElementById("invSurgeVal").textContent = "0%";
  document.getElementById("invDelayVal").textContent = "0 days";
  document.getElementById("budgetCapVal").textContent = "$200,000";
  loadInventoryView();
});

document.getElementById("budgetCapSlider").addEventListener("input", (e) => {
  state.scenario.budget_usd = Number(e.target.value);
  document.getElementById("budgetCapVal").textContent = `$${fmtNum(state.scenario.budget_usd)}`;
  loadBudgetOptimization();
});

document.getElementById("btnDownloadCsv").addEventListener("click", () => {
  const { surge, delay, service_level } = state.scenario;
  window.location.href = `/api/export-csv?surge=${surge}&delay=${delay}&service_level=${service_level}`;
});

// Drag-and-Drop CSV Upload
const csvDrop = document.getElementById("csvDropzone");
const csvInput = document.getElementById("csvFileInput");
["dragenter", "dragover"].forEach((ev) =>
  csvDrop.addEventListener(ev, (e) => {
    e.preventDefault();
    csvDrop.classList.add("dragover");
  })
);
["dragleave", "drop"].forEach((ev) =>
  csvDrop.addEventListener(ev, (e) => {
    e.preventDefault();
    csvDrop.classList.remove("dragover");
  })
);
csvDrop.addEventListener("drop", (e) => {
  const files = e.dataTransfer?.files;
  if (files && files.length) {
    csvInput.files = files;
    document.getElementById("csvFileLabel").textContent = `Selected: ${files[0].name}`;
  }
});

document.getElementById("dataSkuFilter").addEventListener("change", loadDatasetView);
csvInput.addEventListener("change", (e) => {
  const f = e.target.files[0];
  document.getElementById("csvFileLabel").textContent = f ? `Selected: ${f.name}` : "Drop a .csv file here or click to browse";
});

document.getElementById("csvUploadForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const btn = document.getElementById("btnUploadCsv");
  btn.disabled = true;
  btn.textContent = "Ingesting & Training...";
  try {
    const fd = new FormData(e.target);
    const res = await fetch("/api/upload-csv", { method: "POST", body: fd });
    const out = await res.json();
    if (!res.ok) throw new Error(out.detail || "Upload failed");
    showToast(`Ingested ${out.ingestion.rows_ingested} rows for ${out.ingestion.sku} (${out.metrics.wape_pct}% WAPE)`);
    e.target.reset();
    document.getElementById("csvFileLabel").textContent = "Drop a .csv file here or click to browse";
    await loadOverview();
    await loadDatasetView();
  } catch (err) {
    showToast(`Error: ${err.message}`);
  } finally {
    btn.disabled = false;
    btn.textContent = "Ingest & Train Model";
  }
});

document.getElementById("btnCopySap").addEventListener("click", () => {
  if (!state.lastSapPayload) return;
  navigator.clipboard.writeText(JSON.stringify(state.lastSapPayload, null, 2));
  showToast("Copied SAP BAPI JSON to clipboard");
});
document.getElementById("btnDownloadSap").addEventListener("click", () => {
  if (!state.lastSapPayload) return;
  const blob = new Blob([JSON.stringify(state.lastSapPayload, null, 2)], { type: "application/json" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "SAP_BAPI_PO_CREATE1.json";
  a.click();
});

/* ==================== COPILOT DRAWER (XSS-SAFE) ==================== */
function toggleCopilotDrawer(forceState) {
  const drawer = document.getElementById("aiDrawer");
  if (typeof forceState === "boolean") drawer.classList.toggle("open", forceState);
  else drawer.classList.toggle("open");
}

function formatSafeMarkdown(raw) {
  return escHtml(raw)
    .replace(/\*\*(.*?)\*\*/g, "<strong>$1</strong>")
    .replace(/\*(.*?)\*/g, "<em>$1</em>")
    .replace(/`(.*?)`/g, "<code class='mono'>$1</code>");
}

function appendAiMessage(text, role, meta = "") {
  const wrap = document.getElementById("aiMessages");
  const div = document.createElement("div");
  div.className = `ai-msg ${role}`;
  div.innerHTML = formatSafeMarkdown(text) + (meta ? `<div class="ai-msg-meta">${escHtml(meta)}</div>` : "");
  wrap.appendChild(div);
  wrap.scrollTop = wrap.scrollHeight;
}

async function sendCopilotPrompt(promptText) {
  toggleCopilotDrawer(true);
  appendAiMessage(promptText, "user");
  try {
    const res = await fetch("/api/copilot", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        query: promptText,
        surge: state.scenario.surge,
        delay: state.scenario.delay,
        budget_usd: state.scenario.budget_usd,
      }),
    });
    const out = await res.json();
    appendAiMessage(out.answer || "No response.", "bot", out.mode || "OmniChain AI");
  } catch (err) {
    appendAiMessage(`Error: ${err.message}`, "bot");
  }
}

document.getElementById("aiChatForm").addEventListener("submit", (e) => {
  e.preventDefault();
  const inp = document.getElementById("aiChatInput");
  const q = inp.value.trim();
  if (!q) return;
  inp.value = "";
  sendCopilotPrompt(q);
});

// Boot
loadOverview();
