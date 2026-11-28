# OmniChain AI — Probabilistic Demand Forecasting & S&OP Control Tower

[![Live Demo](https://img.shields.io/badge/Live%20App-omnichain--ai--ab8n.onrender.com-0F4C81?style=flat-square&logo=render&logoColor=white)](https://omnichain-ai-ab8n.onrender.com)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Conformal%20GBR-0F4C81?style=flat-square&logo=scikitlearn&logoColor=white)](https://scikit-learn.org)
[![Tests](https://img.shields.io/badge/Tests-12%2F12%20Passing-047857?style=flat-square)](#quick-start)
[![License: MIT](https://img.shields.io/badge/License-MIT-0F172A?style=flat-square)](LICENSE)

**Live Control Tower:** https://omnichain-ai-ab8n.onrender.com · **Swagger API Docs:** https://omnichain-ai-ab8n.onrender.com/docs

An enterprise demand forecasting, anomaly detection, and Sales & Operations Planning (S&OP) control tower built with **Python, Scikit-Learn, FastAPI, SQLite, and Chart.js**. Designed for FMCG distributors and maritime cold-chain importers managing 30–45 day ocean transit corridors.

---

## System Architecture

```mermaid
flowchart LR
    A["Public Rossmann CSV\n(1,017,209 Daily Rows)"] --> B["scripts/download_data.py\n& Live CSV Uploader"]
    B --> C[("SQLite Warehouse\n5,652 Daily Series")]
    C --> D["Feature Pipeline\n(Sin/Cos, Lags 1-30, Rolling)"]
    D --> E["Conformal Quantile GBR\n(P05 / P50 / P95 + 3-Fold CV)"]
    D --> F["Isolation Forest\nAnomaly Detector"]
    E --> G["ABC-XYZ S&OP Engine &\nExact 0/1 Knapsack Allocator"]
    F --> G
    G --> H["FastAPI REST + Grounded\nS&OP Copilot"]
    H --> I["Operational Control Tower UI\n& SAP BAPI_PO_CREATE1"]
```

---

## Core Production Capabilities

| Module | What It Does |
| :--- | :--- |
| **1. Portfolio Control Tower** | Executive KPIs, live sparklines, historical vs. 4-month ML demand outlook (toggleable between **Units** and **Revenue USD**), **ABC-XYZ segmentation matrix**, and prioritized stockout exceptions. |
| **2. Conformal Quantile ML & 3-Fold CV Lab** | Chronological 80/20 holdout + **3-fold expanding-window TimeSeriesSplit CV**, cyclical encodings, lags (`1, 2, 7, 14, 30`), **Conformalized Quantile GBR (`P05 / P50 / P95`)** with monotonic intervals, benchmarked against **Random Forest**, **Ridge Linear AR**, and **Seasonal Naive (Lag-7)**. |
| **3. Isolation Forest Anomaly Overlay** | Unsupervised demand shock detection across historical series with red anomaly markers plotted directly on the demand chart plus root-cause drivers. |
| **4. S&OP Stress-Test & Exact 0/1 Knapsack CFO Optimizer** | Live Safety Stock ($Z \cdot \sigma_d \cdot \sqrt{L}$), Reorder Points (ROP), EOQ, live SQLite stock/lead-time editing (`PATCH /api/skus/{sku}`), port delay stress-testing, and an **Exact 0/1 Dynamic Programming Knapsack** solver that globally maximizes protected revenue under a hard CFO budget cap. |
| **5. Data Warehouse & Drag-and-Drop CSV Trainer** | Inspect real Rossmann records, download a 120-day sample CSV template (`/api/sample-csv`), or drag-and-drop any custom `.csv` to ingest into SQLite and train a live ML model. |
| **6. SAP S/4HANA ERP Export** | Synchronized `BAPI_PO_CREATE1` Purchase Order JSON and downloadable CSV replenishment schedule. |

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Download real public Rossmann dataset & build SQLite warehouse
python scripts/download_data.py

# 3. Train Conformal Quantile GBR, CV Benchmarks & Isolation Forest models
python engine/forecaster.py

# 4. Run the application
python app.py
# Control Tower: http://127.0.0.1:8000 | Swagger Docs: http://127.0.0.1:8000/docs

# 5. Run automated tests (12/12 passing)
python -m unittest discover -s tests -v
```

## Deploy to Render.com

Includes `render.yaml` with automatic health checks (`/api/health`), `$PORT` binding, and automatic model version checks on startup.
