# OmniChain — Demand Forecasting & Inventory Planning App

[![CI](https://github.com/jpbenmont/omnichain-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/jpbenmont/omnichain-ai/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-0F172A?style=flat-square)](LICENSE)

A local/demo demand forecasting and inventory planning web app built with **Python, scikit-learn, FastAPI, SQLite, and Chart.js**. Uses the public **Rossmann retail store dataset** (sampled into SQLite) to demonstrate time-series feature engineering, quantile prediction intervals, anomaly flagging, reorder-point sizing, and budget-constrained allocation.

> **Data Provenance Note:** The 6 default SKUs map public German retail store sales (`rossmann_train.csv`) onto illustrative supply-chain SKUs with synthetic lead times, unit costs, and port corridors so inventory formulas can be demonstrated end-to-end.

---

## What It Actually Does

| Module | Real Implementation |
| :--- | :--- |
| **Forecasting Pipeline** (`engine/forecaster.py`) | Chronological 80/20 split + 3-fold expanding-window `TimeSeriesSplit` CV using calendar cyclical encodings, lags (`1, 2, 7, 14, 30`), and shifted rolling stats. Trains `GradientBoostingRegressor` (point + `P05`/`P95` quantile models with conformal residual adjustment) compared against Random Forest, Ridge AR, and Lag-7 Seasonal Naive. |
| **Proper Evaluation Metrics** | Reports **WAPE** (`Σ\|A−F\| / ΣA`), **Forecast Bias** (`Σ(F−A) / ΣA`), **MAE**, **RMSE**, **MAPE** (diagnostic only), **R²**, **Pinball Loss** (`P05`/`P95`), **PICP** (interval coverage), and **MPIW** (mean interval width). |
| **Anomaly Flagging** | Unsupervised `IsolationForest` on rolling demand deviations (`pct_dev_30`, `pct_dev_7`, `rolling_std_7`). |
| **Inventory & Budget Solver** (`engine/inventory_optimizer.py`) | Safety Stock (`Z · σ · √L`), Reorder Point, EOQ, ABC-XYZ grouping, live SQLite stock updates (`PATCH /api/skus/{sku}`), and a discretized 0/1 Dynamic Programming knapsack allocator (`$500` steps) under a hard budget cap. |
| **Query Assistant** (`engine/ai_copilot.py`) | Deterministic keyword routing over live SQLite telemetry; optionally calls Gemini 2.5 Flash if `GEMINI_API_KEY` is configured. |
| **API Hardening & QA** | `.csv`-only upload validation, 5 MB cap (`413`), BOM/Latin-1/delimiter/DD-MM-YYYY parsing, zero-demand day preservation with gap/dupe `data_quality` reporting, safe MAPE (skips zero actuals), SQLite WAL mode, configurable CORS, `X-Request-ID` logging, non-root `Dockerfile`, `unittest` suite, and GitHub Actions CI. |

---

## Architecture

```mermaid
flowchart LR
    A["Public Rossmann CSV\n(or User CSV Upload)"] --> B[("SQLite DB\n5,652 Daily Rows")]
    B --> C["Lag & Rolling Features"]
    C --> D["Quantile GBR (P05/P50/P95)\n+ 3-Fold CV + WAPE/Bias/PICP"]
    C --> E["Isolation Forest\nAnomaly Flags"]
    D --> F["ROP / EOQ / ABC-XYZ\n+ 0/1 DP Knapsack"]
    E --> F
    F --> G["FastAPI REST + Web UI\n+ CSV / JSON Export"]
```

---

## Honest Limitations (What This Does NOT Do)

- **Synthetic SKU mapping:** Default SKU names, costs, lead times, and ocean ports are illustrative wrappers around public Rossmann retail store sales — not live cold-chain import data.
- **Future calendar heuristics:** For forward horizons beyond known history, `is_promo` and `is_holiday` are approximated with simple calendar/rate heuristics rather than real promotional calendars.
- **No live SAP integration:** `/api/export-sap` outputs a *schema-compatible JSON payload* (`BAPI_PO_CREATE1` structure); there is no live SAP RFC or OData connection.
- **Rule-based assistant:** The drawer answers queries with keyword rules unless `GEMINI_API_KEY` is provided.
- **No user authentication:** Designed as a single-tenant local/portfolio demo backed by SQLite (and `joblib` model files). Avoid exposing untrusted `joblib` uploads in multi-tenant production.
- **No hosted demo URL:** Run locally or via Docker below.

---

## Quick Start

### Local (Python 3.11+)
```bash
pip install -r requirements.txt
python scripts/download_data.py    # downloads/builds SQLite data from Rossmann CSV
python engine/forecaster.py        # trains models & prints WAPE / Bias / CV / PICP / MPIW
uvicorn app:app --host 127.0.0.1 --port 8000
# UI: http://127.0.0.1:8000 | OpenAPI docs: http://127.0.0.1:8000/docs
```

### Docker
```bash
docker build -t omnichain .
docker run --rm -p 8000:8000 -e ALLOWED_ORIGINS=http://localhost:8000 omnichain
```

### Environment Variables
| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `PORT` | `8000` | HTTP bind port |
| `HOST` | `127.0.0.1` | Bind interface |
| `ALLOWED_ORIGINS` | `http://127.0.0.1:8000,http://localhost:8000` | Comma-separated CORS origins |
| `MAX_UPLOAD_MB` | `5` | Max `.csv` upload size (HTTP `413` above limit) |
| `GEMINI_API_KEY` | *(optional)* | Enables optional LLM synthesis in `/api/copilot` |

### Run Tests
```bash
python -m unittest discover -s tests -v
```
