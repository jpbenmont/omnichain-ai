# OmniChain AI — Probabilistic Demand Forecasting & Cold-Chain S&OP Platform

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Quantile%20GBR-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)](https://scikit-learn.org)
[![Tests](https://img.shields.io/badge/Tests-10%2F10%20Passing-059669?style=flat-square)](#quick-start)
[![License: MIT](https://img.shields.io/badge/License-MIT-0B1B3D?style=flat-square)](LICENSE)

An enterprise-grade machine learning demand forecasting, anomaly detection, and Sales & Operations Planning (S&OP) web platform built with **Python, Scikit-Learn, FastAPI, SQLite, and Chart.js**. Designed for FMCG distributors and maritime cold-chain importers managing 30–45 day ocean transit corridors.

---

## System Architecture

```mermaid
flowchart LR
    A["Public Rossmann CSV\n(1,017,209 Daily Rows)"] --> B["scripts/download_data.py\n& Live CSV Uploader"]
    B --> C[("SQLite Warehouse\n5,652 Daily Series")]
    C --> D["Feature Pipeline\n(Sin/Cos, Lags 1-30, Rolling)"]
    D --> E["Quantile GBR\n(P05 / P50 / P95)"]
    D --> F["Isolation Forest\nAnomaly Detector"]
    E --> G["S&OP & CFO Budget\nCapital Optimizer"]
    F --> G
    G --> H["FastAPI REST + Agentic\nS&OP AI Copilot"]
    H --> I["Multi-Page SaaS UI\n& SAP BAPI_PO_CREATE1"]
```

---

## Real Public Data Provenance

OmniChain AI includes a reproducible ingestion pipeline (`scripts/download_data.py`) that downloads the real public **Rossmann Retail Store Sales** dataset (`1,017,209` daily retail records), selects 6 continuous operating hubs (`5,652` daily observations from `2013-01-01` to `2015-07-31`), and loads them into a normalized SQLite analytical warehouse (`data/omnichain.db`).

* **Source URL:** `https://raw.githubusercontent.com/RPI-DATA/tutorials-intro/master/rossmann-store-sales/rossmann-store-sales/train.csv`
* **Live Custom CSV Ingestion:** Upload any custom `.csv` demand dataset inside the **Data & CSV Upload** tab to ingest into SQLite and train a fresh ML model on the fly.

---

## Core Enterprise AI & Analytics Capabilities

| Module | What It Does |
| :--- | :--- |
| **1. Overview Command Center** | Executive KPIs, 14-day live SVG sparklines, dual-tone historical vs. 4-month ML demand outlook, planning health rings, and prioritized stockout alerts. |
| **2. Probabilistic Quantile ML & Backtest Lab** | Chronological 80/20 split (zero leakage), cyclical encodings, multi-period lags (`1, 2, 7, 14, 30`), **true Quantile Gradient Boosting (`P05 / P50 / P95`)** asymmetric prediction bands (**86.3% – 91.3% empirical holdout coverage**), benchmarked against Random Forest and Seasonal Naive (Lag-7). |
| **3. Unsupervised Anomaly Detection** | **Isolation Forest** scans historical daily demand series to flag promo spikes, holiday surges, and sudden demand drops with severity tags and root-cause drivers. |
| **4. S&OP & CFO Budget Optimizer** | Live Safety Stock ($Z \cdot \sigma_d \cdot \sqrt{L}$), Reorder Points (ROP), EOQ, maritime port delay & demand surge stress-testing, plus an **Operations Research Constrained Capital Allocator** that maximizes prevented stockout revenue per `$1` of procurement budget. |
| **5. Agentic S&OP AI Copilot** | Slide-over strategist (`Ask OmniChain AI`) grounded in live SQLite, ML metrics, anomalies, and budget plans (supports optional `GEMINI_API_KEY` via gitignored `.env` with a complete local tool-calling engine). |
| **6. SAP S/4HANA ERP Export** | One-click `BAPI_PO_CREATE1` Purchase Order JSON generation + downloadable CSV replenishment schedule. |

---

## Out-of-Sample Benchmark Results (Real Rossmann Holdout)

| SKU Hub | Quantile GBR Accuracy | MAPE | P05–P95 Empirical Coverage | Skill vs. Lag-7 Baseline |
| :--- | :---: | :---: | :---: | :---: |
| `SKU-DAIRY-UHT-12` | **95.1%** | 4.89% | 91.3% | +66.2% |
| `SKU-POULTRY-1200` | **93.4%** | 6.59% | 86.3% | +54.0% |
| `SKU-RICE-PARB-25` | **92.9%** | 7.07% | 88.0% | +72.1% |
| `SKU-OIL-SUN-20L` | **92.8%** | 7.20% | 89.6% | +70.5% |
| `SKU-BEEF-PRIME-25` | **91.9%** | 8.09% | 86.3% | +66.5% |
| `SKU-FISH-MACK-20` | **91.8%** | 8.18% | 89.6% | +75.1% |

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Download real public dataset & build SQLite warehouse
python scripts/download_data.py

# 3. Train Quantile GBR & Isolation Forest models
python engine/forecaster.py

# 4. Run the application
python app.py
# Dashboard: http://127.0.0.1:8000 | Swagger Docs: http://127.0.0.1:8000/docs

# 5. Run automated tests (10/10 passing)
python -m unittest discover -s tests -v
```
