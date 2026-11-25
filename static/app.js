/* OmniChain AI — Clean Modular Client Controller */

const state = {
  view: "overview",
  overview: null,
  skus: [],
  activeSku: "SKU-POULTRY-1200",
  scenario: { surge: 0, delay: 0, service_level: 0.95, budget_usd: 200000 },
  alertFilter: "all",
  charts: {},
  lastSapPayload: null,
};

const fmtNum = (n) => Number(n || 0).toLocaleString("en-US");
const fmtUsd = (n) => {
  const v = Number(n || 0);
  if (v >= 1_000_000) return `$${(v / 1_000_000).toFixed(2)}M`;
  if (v >= 1_000) return `$${(v / 1_000).toFixed(1)}K`;
  return `$${v.toFixed(0)}`;
};

function showToast(msg) {
  const el = document.getElementById("toast");
  el.textContent = msg;
  el.classList.add("show");
  clearTimeout(window._toastTimer);
  window._toastTimer = setTimeout(() => el.classList.remove("show"), 3200);
}

const VIEW_TITLES = {
  overview: "Overview · Real-Data Demand & Cold-Chain S&OP",
  forecast: "Demand Forecasting · Chronological ML Evaluation & 90% CI",
  inventory: "S&OP Planner · Dynamic Reorder Points & Scenario Stress-Testing",
  data: "Data Warehouse · Rossmann Public Dataset & Custom CSV Ingestion",
  sap: "SAP S/4HANA Export · BAPI_PO_CREATE1 Purchase Order Studio",
};

function switchView(viewName) {
  state.view = viewName;
  document.querySelectorAll(".view").forEach((v) => v.classList.remove("active"));
  document.getElementById(`view-${viewName}`).classList.add("active");
  document.querySelectorAll(".nav-btn[data-view]").forEach((b) => {
    b.classList.toggle("active", b.dataset.view === viewName);
  });
  document.getElementById("topbarSubtitle").textContent = VIEW_TITLES[viewName] || "";

  if (viewName === "forecast") loadForecastView();
  if (viewName === "inventory") loadInventoryView();
  if (viewName === "data") loadDatasetView();
  if (viewName === "sap") loadSapView();
}

function buildMiniSparkline(values, color, type = "line") {
  if (!values || !values.length) return "";
  const w = 220, h = 36, pad = 3;
  const min = Math.min(...values), max = Math.max(...values);
  const range = max - min || 1;

  if (type === "bar") {
    const bw = (w - pad * 2) / values.length - 3;
    const bars = values
      .map((v, i) => {
        const bh = Math.max(4, ((v - min) / range) * (h - 8) + 6);
        const x = pad + i * (bw + 3);
        const y = h - bh;
        const opacity = i === values.length - 1 ? 1 : 0.32;
        return `<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${Math.max(4, bw).toFixed(1)}" height="${bh.toFixed(1)}" rx="3" fill="${color}" fill-opacity="${opacity}"/>`;
      })
      .join("");
    return `<svg viewBox="0 0 ${w} ${h}" width="100%" height="36" preserveAspectRatio="none">${bars}</svg>`;
  }

  const pts = values
    .map((v, i) => {
      const x = pad + (i / Math.max(1, values.length - 1)) * (w - pad * 2);
      const y = h - pad - ((v - min) / range) * (h - pad * 2);
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(" ");
  const area = `${pad},${h} ${pts} ${w - pad},${h}`;
  return `
    <svg viewBox="0 0 ${w} ${h}" width="100%" height="36" preserveAspectRatio="none">
      <polygon points="${area}" fill="${color}" fill-opacity="0.10"/>
      <polyline points="${pts}" fill="none" stroke="${color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>
    </svg>`;
}

function buildRingSvg(pct, label, color, displayText) {
  const r = 26, c = 2 * Math.PI * r;
  const clamped = Math.max(0, Math.min(100, pct));
  const offset = c - (clamped / 100) * c;
  return `
    <div class="ring-item">
      <svg class="ring-svg" viewBox="0 0 66 66">
        <circle cx="33" cy="33" r="${r}" fill="none" stroke="#e9eef5" stroke-width="5.5"/>
        <circle cx="33" cy="33" r="${r}" fill="none" stroke="${color}" stroke-width="5.5"
          stroke-dasharray="${c.toFixed(1)}" stroke-dashoffset="${offset.toFixed(1)}"
          stroke-linecap="round" transform="rotate(-90 33 33)"/>
        <text x="33" y="37" text-anchor="middle" font-size="13" font-weight="800" fill="#0f172a">${displayText}</text>
      </svg>
      <div class="ring-label">${label}</div>
    </div>`;
}

async function loadOverview() {
  const res = await fetch("/api/overview");
  const data = await res.json();
  state.overview = data;
  state.skus = data.skus;

  const s = data.summary;
  const m = data.metadata || {};

  // Populate SKU selectors across views
  const fcSel = document.getElementById("fcSkuSelect");
  const dataSel = document.getElementById("dataSkuFilter");
  fcSel.innerHTML = data.skus
    .map((k) => `<option value="${k.sku}" ${k.sku === state.activeSku ? "selected" : ""}>${k.sku} — ${k.category}</option>`)
    .join("");
  dataSel.innerHTML = `<option value="">All SKUs (${data.skus.length})</option>` + data.skus
    .map((k) => `<option value="${k.sku}">${k.sku} — ${k.category}</option>`)
    .join("");

  // Topbar & Nav badge
  const badge = document.getElementById("criticalNavBadge");
  if (s.critical_skus > 0) {
    badge.textContent = s.critical_skus;
    badge.classList.add("visible");
    document.getElementById("topbarAlertChip").textContent = `${s.critical_skus} Critical SKU${s.critical_skus > 1 ? "s" : ""} · Reorder Needed`;
  } else {
    badge.classList.remove("visible");
    document.getElementById("topbarAlertChip").textContent = `All ${s.total_skus} SKUs Covered · 95% SLA`;
  }

  // Hero & Provenance
  document.getElementById("heroAccuracy").textContent = `${s.avg_forecast_accuracy_pct}%`;
  document.getElementById("heroRisk").textContent = fmtUsd(s.total_sales_at_risk_usd);
  document.getElementById("metaRawRows").textContent = fmtNum(m.raw_total_rows || 0);
  document.getElementById("metaWarehouseRows").textContent = fmtNum(m.warehouse_rows || 0);
  document.getElementById("metaDateSpan").textContent = `${m.date_min || ""} → ${m.date_max || ""}`;

  // 4 KPI Cards
  document.getElementById("kpiDemand30d").textContent = fmtNum(s.next_30d_units_needed);
  document.getElementById("kpiAccFooter").textContent = `${s.avg_forecast_accuracy_pct}%`;
  document.getElementById("kpiSkuCount").textContent = s.total_skus;

  document.getElementById("kpiContainers").textContent = fmtNum(s.total_containers_to_order);
  document.getElementById("kpiOrderVal").textContent = fmtUsd(s.total_order_value_usd);
  document.getElementById("kpiCritical").textContent = s.critical_skus;

  document.getElementById("kpiCapital").textContent = fmtUsd(s.total_working_capital_usd);
  document.getElementById("kpiRiskFooter").textContent = fmtUsd(s.total_sales_at_risk_usd);
  document.getElementById("kpiWatch").textContent = s.watch_skus;

  document.getElementById("kpiInStock").textContent = `${s.in_stock_rate_pct}%`;
  document.getElementById("kpiHealthy").textContent = `${s.healthy_skus}/${s.total_skus}`;

  const sp1 = data.skus[0]?.sparkline_14d || [10, 12, 11, 14];
  const sp2 = data.skus.map((k) => Math.max(1, k.recommended_containers || 1));
  const sp3 = data.skus[1]?.sparkline_14d || sp1;
  const sp4 = data.skus.map((k) => k.model_accuracy_pct);

  document.getElementById("spark1").innerHTML = buildMiniSparkline(sp1, "#0284c7", "line");
  document.getElementById("spark2").innerHTML = buildMiniSparkline(sp2, "#6366f1", "bar");
  document.getElementById("spark3").innerHTML = buildMiniSparkline(sp3, "#f06449", "line");
  document.getElementById("spark4").innerHTML = buildMiniSparkline(sp4, "#10b981", "bar");

  // Planning Health Rings
  const healthyPct = Math.round((s.healthy_skus / Math.max(1, s.total_skus)) * 100);
  document.getElementById("planningHealthRings").innerHTML =
    buildRingSvg(s.avg_forecast_accuracy_pct, "Accuracy", "#0284c7", `${Math.round(s.avg_forecast_accuracy_pct)}%`) +
    buildRingSvg(s.in_stock_rate_pct, "In-stock", "#f06449", `${Math.round(s.in_stock_rate_pct)}%`) +
    buildRingSvg(healthyPct, "Healthy", "#10b981", `${s.healthy_skus}/${s.total_skus}`) +
    buildRingSvg(100, "Data Feeds", "#6366f1", "100%");

  document.getElementById("healthHealthyPill").textContent = `${s.healthy_skus} / ${s.total_skus}`;
  document.getElementById("healthModelsPill").textContent = `${s.total_skus} Active`;

  renderOverviewOutlookChart(data.demand_outlook);
  renderAlerts();
}

function renderOverviewOutlookChart(series) {
  const ctx = document.getElementById("overviewOutlookChart");
  if (state.charts.outlook) state.charts.outlook.destroy();

  state.charts.outlook = new Chart(ctx, {
    type: "bar",
    data: {
      labels: series.map((d) => d.ym),
      datasets: [
        {
          label: "Monthly Units",
          data: series.map((d) => d.total_units),
          backgroundColor: series.map((d) => (d.is_forecast ? "#0ea5e9" : "#1e2d4d")),
          borderRadius: 8,
          maxBarThickness: 34,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { display: false },
        tooltip: {
          backgroundColor: "#ffffff",
          titleColor: "#0f172a",
          bodyColor: "#475569",
          borderColor: "#e5ebf3",
          borderWidth: 1,
          padding: 10,
          callbacks: {
            label: (ctx) => `${series[ctx.dataIndex].is_forecast ? "Forecast" : "Sold"}: ${fmtNum(ctx.parsed.y)} units`,
          },
        },
      },
      scales: {
        x: { grid: { display: false }, ticks: { color: "#7c8ba1", font: { size: 11 } } },
        y: {
          grid: { color: "#eef2f7" },
          border: { display: false },
          ticks: { color: "#7c8ba1", font: { size: 11 }, callback: (v) => (v >= 1000 ? `${(v / 1000).toFixed(0)}k` : v) },
        },
      },
    },
  });
}

function renderAlerts() {
  const list = document.getElementById("overviewAlertsList");
  const all = state.overview?.alerts || [];
  const filtered = state.alertFilter === "urgent" ? all.filter((a) => a.severity === "urgent") : all;

  if (!filtered.length) {
    list.innerHTML = `<div style="padding:18px 0;color:var(--text-muted);font-size:13px;">No urgent alerts for this filter.</div>`;
    return;
  }

  list.innerHTML = filtered
    .map(
      (a) => `
      <div class="alert-row">
        <div class="alert-left">
          <div class="alert-icon ${a.severity}">${a.severity === "urgent" ? "!" : a.severity === "warning" ? "•" : "✓"}</div>
          <div>
            <div class="alert-title">${a.title}</div>
            <div class="alert-sub">${a.subtitle}</div>
          </div>
        </div>
        <button class="btn btn-navy btn-sm" onclick="openSkuForecast('${a.sku}')">Inspect</button>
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

/* ==================== VIEW 2: FORECASTING ==================== */
async function loadForecastView() {
  const sku = document.getElementById("fcSkuSelect").value || state.activeSku;
  state.activeSku = sku;
  const horizon = document.getElementById("fcHorizonSelect").value || 90;
  const surge = document.getElementById("fcSurgeSlider").value || 0;

  const res = await fetch(`/api/forecast?sku=${encodeURIComponent(sku)}&horizon=${horizon}&surge=${surge}`);
  const data = await res.json();
  const m = data.metrics;

  document.getElementById("fcAcc").textContent = `${m.accuracy_pct}%`;
  document.getElementById("fcMape").textContent = `MAPE: ${m.mape}% · MAE: ${m.mae}`;
  document.getElementById("fcSkill").textContent = `${m.skill_vs_baseline_pct >= 0 ? "+" : ""}${m.skill_vs_baseline_pct}%`;
  document.getElementById("fcTotalUnits").textContent = fmtNum(data.total_predicted_units);
  document.getElementById("fcAvgDaily").textContent = `Avg ${data.avg_daily_demand} units / day`;
  document.getElementById("fcRmse").textContent = `${m.rmse}`;
  document.getElementById("fcTestWindow").textContent = `Holdout: ${m.test_samples} days (${m.test_period})`;
  document.getElementById("fcChartTitle").textContent = `${data.sku_info?.sku_name || sku} — ${horizon}-Day Forecast`;

  // Forward Forecast Chart
  const hist = data.historical_recent;
  const fc = data.forecast;
  const labels = [...hist.map((d) => d.date), ...fc.map((d) => d.date)];
  const histLine = [...hist.map((d) => d.demand), ...fc.map(() => null)];
  const predLine = [...hist.map((_, i) => (i === hist.length - 1 ? hist[i].demand : null)), ...fc.map((d) => d.predicted_demand)];
  const upperLine = [...hist.map(() => null), ...fc.map((d) => d.upper_bound)];
  const lowerLine = [...hist.map(() => null), ...fc.map((d) => d.lower_bound)];

  if (state.charts.forecastMain) state.charts.forecastMain.destroy();
  state.charts.forecastMain = new Chart(document.getElementById("forecastMainChart"), {
    type: "line",
    data: {
      labels,
      datasets: [
        { label: "Actual (Last 30d)", data: histLine, borderColor: "#1e2d4d", borderWidth: 2.3, pointRadius: 0, tension: 0.25 },
        { label: "90% Upper Bound", data: upperLine, borderColor: "transparent", backgroundColor: "rgba(14,165,233,0.14)", fill: "+1", pointRadius: 0, tension: 0.25 },
        { label: "90% Lower Bound", data: lowerLine, borderColor: "transparent", fill: false, pointRadius: 0, tension: 0.25 },
        { label: "Gradient Boosting Forecast", data: predLine, borderColor: "#0ea5e9", borderWidth: 2.5, pointRadius: 0, tension: 0.25 },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      interaction: { mode: "index", intersect: false },
      plugins: { legend: { position: "top", labels: { boxWidth: 10, font: { size: 11.5 } } } },
      scales: {
        x: { grid: { display: false }, ticks: { maxTicksLimit: 10, color: "#7c8ba1", font: { size: 11 } } },
        y: { grid: { color: "#eef2f7" }, border: { display: false }, ticks: { color: "#7c8ba1", font: { size: 11 } } },
      },
    },
  });

  // Backtest Chart
  if (state.charts.backtest) state.charts.backtest.destroy();
  state.charts.backtest = new Chart(document.getElementById("backtestChart"), {
    type: "line",
    data: {
      labels: data.backtest.map((d) => d.date),
      datasets: [
        { label: "Actual Holdout", data: data.backtest.map((d) => d.actual), borderColor: "#1e2d4d", borderWidth: 2, pointRadius: 1.5, tension: 0.2 },
        { label: "Predicted Holdout", data: data.backtest.map((d) => d.predicted), borderColor: "#f06449", borderDash: [5, 3], borderWidth: 2, pointRadius: 0, tension: 0.2 },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { position: "top", labels: { boxWidth: 10, font: { size: 11.5 } } } },
      scales: {
        x: { grid: { display: false }, ticks: { maxTicksLimit: 7, color: "#7c8ba1", font: { size: 11 } } },
        y: { grid: { color: "#eef2f7" }, border: { display: false }, ticks: { color: "#7c8ba1", font: { size: 11 } } },
      },
    },
  });

  // Benchmarks Table
  document.getElementById("benchmarkTableBody").innerHTML = data.benchmarks
    .map(
      (b) => `
      <tr style="${b.is_primary ? "background:#f0f9ff;font-weight:600;" : ""}">
        <td>${b.model}</td>
        <td class="tabular">${b.accuracy_pct}%</td>
        <td class="tabular">${b.mape}%</td>
        <td class="tabular">${b.rmse}</td>
        <td class="tabular">${b.r2}</td>
      </tr>`
    )
    .join("");

  // Feature Importance Bars
  const entries = Object.entries(data.feature_importance).slice(0, 6);
  const maxImp = Math.max(...entries.map(([, v]) => v), 0.01);
  document.getElementById("featureImpList").innerHTML = entries
    .map(
      ([col, val]) => `
      <div class="feat-row">
        <span style="font-weight:600;color:var(--text-secondary)">${col}</span>
        <div class="feat-bar-bg"><div class="feat-bar-fill" style="width:${(val / maxImp) * 100}%"></div></div>
        <span class="tabular" style="text-align:right;color:var(--text-muted)">${(val * 100).toFixed(1)}%</span>
      </div>`
    )
    .join("");

  // Empirical P05-P95 coverage & Isolation Forest Anomaly Log
  document.getElementById("fcCoverageBadge").textContent =
    `Empirical P05–P95 Coverage: ${m.quantile_coverage_pct || 89}%`;
  const anomalies = data.anomalies || [];
  document.getElementById("anomaliesTableBody").innerHTML = anomalies.slice(0, 10)
    .map(
      (a) => `
      <tr>
        <td class="tabular" style="font-weight:600">${a.date}</td>
        <td class="tabular" style="font-weight:700">${a.actual_demand}</td>
        <td class="tabular">${a.expected_baseline}</td>
        <td class="tabular" style="font-weight:700;color:${a.deviation_pct >= 0 ? "var(--sky-600)" : "var(--coral-600)"}">${a.deviation_pct >= 0 ? "+" : ""}${a.deviation_pct}%</td>
        <td>${a.direction}</td>
        <td>${a.driver}</td>
        <td><span class="badge ${a.severity === "High" ? "badge-critical" : "badge-watch"}">${a.severity}</span></td>
      </tr>`
    )
    .join("") || `<tr><td colspan="7" style="color:var(--text-muted);text-align:center;">No anomalies detected.</td></tr>`;
}

/* ==================== VIEW 3: S&OP PLANNER ==================== */
async function loadInventoryView() {
  const { surge, delay, service_level } = state.scenario;
  const res = await fetch(`/api/inventory?surge=${surge}&delay=${delay}&service_level=${service_level}`);
  const data = await res.json();

  document.getElementById("invScenarioBadge").textContent =
    `Surge ${surge >= 0 ? "+" : ""}${surge}% · Delay +${delay}d · SLA ${Math.round(service_level * 100)}%`;

  document.getElementById("inventoryTableBody").innerHTML = data.skus
    .map((s) => {
      const cls = s.status === "Critical" ? "badge-critical" : s.status === "Watch" ? "badge-watch" : "badge-healthy";
      return `
        <tr style="cursor:pointer" onclick="openSkuForecast('${s.sku}')">
          <td>
            <div style="font-weight:700">${s.sku}</div>
            <div style="font-size:11.5px;color:var(--text-muted)">${s.category} · ${s.origin_port}</div>
          </td>
          <td class="tabular">${fmtNum(s.on_hand_units)}</td>
          <td class="tabular">${s.avg_daily_demand}/d</td>
          <td class="tabular">${s.effective_lead_time_days}d</td>
          <td class="tabular">${fmtNum(s.safety_stock)}</td>
          <td class="tabular" style="font-weight:700">${fmtNum(s.reorder_point)}</td>
          <td class="tabular" style="font-weight:700;color:${s.status === "Critical" ? "var(--coral-600)" : "inherit"}">${s.days_of_supply}d</td>
          <td class="tabular">${s.recommended_containers > 0 ? `${s.recommended_containers} box (${fmtNum(s.recommended_order_units)})` : "—"}</td>
          <td class="tabular">${s.order_value_usd > 0 ? fmtUsd(s.order_value_usd) : "$0"}</td>
          <td><span class="badge ${cls}">${s.status}</span></td>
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
    ["Containers Funded", `${s.containers_funded} / ${s.containers_needed}`, `${s.coverage_pct}% order coverage`],
    ["Revenue Protected", fmtUsd(s.revenue_protected_usd), "at-risk sales safeguarded"],
    ["Capital ROI", `${s.capital_roi_x}x`, "revenue protected per $1 spent"],
  ]
    .map(
      ([lbl, val, sub]) => `
      <div class="health-pill">
        <span>${lbl}</span>
        <strong class="tabular" style="font-size:18px;display:block;margin:2px 0;">${val}</strong>
        <span style="font-size:11px;">${sub}</span>
      </div>`
    )
    .join("");

  document.getElementById("budgetTableBody").innerHTML = data.allocations
    .map(
      (a) => `
      <tr>
        <td style="font-weight:700">${a.sku}</td>
        <td><span class="badge ${a.status === "Critical" ? "badge-critical" : a.status === "Watch" ? "badge-watch" : "badge-healthy"}">${a.status}</span></td>
        <td class="tabular">${a.containers_needed}</td>
        <td class="tabular" style="font-weight:700;color:var(--emerald-600)">${a.containers_funded}</td>
        <td class="tabular" style="color:${a.unfunded_containers > 0 ? "var(--coral-600)" : "var(--text-muted)"}">${a.unfunded_containers}</td>
        <td class="tabular">${fmtUsd(a.allocated_usd)}</td>
        <td class="tabular" style="font-weight:700">${fmtUsd(a.revenue_protected_usd)}</td>
      </tr>`
    )
    .join("");
}

/* ==================== VIEW 4: DATA EXPLORER ==================== */
async function loadDatasetView() {
  const sku = document.getElementById("dataSkuFilter").value;
  const res = await fetch(`/api/dataset?limit=80${sku ? `&sku=${encodeURIComponent(sku)}` : ""}`);
  const data = await res.json();
  const m = data.metadata || {};

  document.getElementById("fullMetadataList").innerHTML = [
    ["Source Dataset", m.source_name || "Rossmann Retail Store Sales"],
    ["Raw Rows Scanned", fmtNum(m.raw_total_rows || 0)],
    ["SQLite Warehouse Rows", fmtNum(m.warehouse_rows || 0)],
    ["Active SKUs", m.sku_count || data.skus.length],
    ["Date Range", `${m.date_min || ""} → ${m.date_max || ""}`],
    ["Ingested At (UTC)", m.ingested_at_utc || "--"],
  ]
    .map(([k, v]) => `<div class="cycle-item"><span>${k}</span><strong class="tabular">${v}</strong></div>`)
    .join("");

  document.getElementById("datasetTableBody").innerHTML = data.records
    .map(
      (r) => `
      <tr>
        <td class="tabular">${r.date}</td>
        <td style="font-weight:600">${r.sku}</td>
        <td>${r.category}</td>
        <td class="tabular">${r.source_store_id || "Custom"}</td>
        <td class="tabular" style="font-weight:700">${r.daily_demand}</td>
        <td class="tabular">${fmtNum(r.raw_sales)}</td>
        <td>${r.is_promo ? '<span class="badge badge-info">Promo</span>' : "—"}</td>
        <td>${r.is_holiday ? '<span class="badge badge-watch">Holiday</span>' : "—"}</td>
      </tr>`
    )
    .join("");
}

/* ==================== VIEW 5: SAP ERP EXPORT ==================== */
async function loadSapView() {
  const { surge, delay, service_level } = state.scenario;
  const res = await fetch(`/api/export-sap?surge=${surge}&delay=${delay}&service_level=${service_level}`);
  const data = await res.json();
  state.lastSapPayload = data;
  document.getElementById("sapLineCount").textContent = `${data.REPLENISHMENT_LINES_COUNT} Order Line${data.REPLENISHMENT_LINES_COUNT === 1 ? "" : "s"}`;
  document.getElementById("sapMetaSub").textContent = `Scenario: Surge ${surge}% · Delay +${delay}d · Service Level ${Math.round(service_level * 100)}%`;
  document.getElementById("sapJsonPre").textContent = JSON.stringify(data, null, 2);
}

/* ==================== EVENT WIRING ==================== */
document.querySelectorAll(".nav-btn[data-view]").forEach((btn) => {
  btn.addEventListener("click", () => switchView(btn.dataset.view));
});

document.getElementById("alertFilterTabs").addEventListener("click", (e) => {
  if (!e.target.classList.contains("pill-tab")) return;
  document.querySelectorAll("#alertFilterTabs .pill-tab").forEach((t) => t.classList.remove("active"));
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
    showToast(`Retrained ${out.sku} — Accuracy ${out.metrics.accuracy_pct}%`);
    await loadForecastView();
  } finally {
    btn.disabled = false;
    btn.textContent = "Retrain ML Model";
  }
});

// Inventory Scenario Sliders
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

/* ==================== AI COPILOT DRAWER ==================== */
function toggleCopilotDrawer(forceState) {
  const drawer = document.getElementById("aiDrawer");
  if (typeof forceState === "boolean") {
    drawer.classList.toggle("open", forceState);
  } else {
    drawer.classList.toggle("open");
  }
}

function appendAiMessage(text, role, meta = "") {
  const wrap = document.getElementById("aiMessages");
  const div = document.createElement("div");
  div.className = `ai-msg ${role}`;
  const formatted = text.replace(/\*\*(.*?)\*\*/g, "<strong>$1</strong>").replace(/\*(.*?)\*/g, "<em>$1</em>");
  div.innerHTML = formatted + (meta ? `<div class="ai-msg-meta">${meta}</div>` : "");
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

document.getElementById("btnDownloadCsv").addEventListener("click", () => {
  const { surge, delay, service_level } = state.scenario;
  window.location.href = `/api/export-csv?surge=${surge}&delay=${delay}&service_level=${service_level}`;
});

// CSV Upload
document.getElementById("dataSkuFilter").addEventListener("change", loadDatasetView);
document.getElementById("csvFileInput").addEventListener("change", (e) => {
  const f = e.target.files[0];
  document.getElementById("csvFileLabel").textContent = f ? `Selected: ${f.name}` : "Click to choose a .csv file";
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
    showToast(`Ingested ${out.ingestion.rows_ingested} rows for ${out.ingestion.sku} (Accuracy ${out.metrics.accuracy_pct}%)`);
    e.target.reset();
    document.getElementById("csvFileLabel").textContent = "Click to choose a .csv file";
    await loadOverview();
    await loadDatasetView();
  } catch (err) {
    showToast(`Error: ${err.message}`);
  } finally {
    btn.disabled = false;
    btn.textContent = "Ingest & Train Model";
  }
});

// SAP Export Actions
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

// Boot
loadOverview();
