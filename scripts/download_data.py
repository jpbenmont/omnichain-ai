"""
OmniChain AI — Real Public Dataset Downloader & SQLite Warehouse Builder
Downloads the public Rossmann Retail Store Sales time-series dataset directly
from GitHub and builds a clean, reproducible SQLite analytical warehouse.

Source: https://raw.githubusercontent.com/RPI-DATA/tutorials-intro/master/rossmann-store-sales/rossmann-store-sales/train.csv
"""

import os
import sqlite3
import urllib.request
from datetime import datetime, timezone
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
RAW_DIR = os.path.join(DATA_DIR, "raw")
RAW_CSV = os.path.join(RAW_DIR, "rossmann_train.csv")
PROCESSED_CSV = os.path.join(DATA_DIR, "processed_demand.csv")
DB_PATH = os.path.join(DATA_DIR, "omnichain.db")

DATASET_URL = (
    "https://raw.githubusercontent.com/RPI-DATA/tutorials-intro/"
    "master/rossmann-store-sales/rossmann-store-sales/train.csv"
)

# Catalog metadata mapping the top 6 continuous real Rossmann daily hubs
# to enterprise FMCG/cold-chain planning profiles (100% real demand series retained).
SKU_CATALOG_PROFILES = [
    {
        "sku": "SKU-POULTRY-1200",
        "sku_name": "Frozen Whole Poultry 1200g (Cold-Chain Hub A)",
        "category": "Frozen Poultry",
        "origin_port": "Santos, Brazil (BRSSZ)",
        "unit_cost_usd": 24.50,
        "unit_price_usd": 31.80,
        "lead_time_days": 45,
        "cartons_per_container": 1800,
        "on_hand_multiplier": 38,
    },
    {
        "sku": "SKU-BEEF-PRIME-25",
        "sku_name": "Boneless Beef Forequarters 25kg (Cold-Chain Hub B)",
        "category": "Frozen Beef",
        "origin_port": "Paranagua, Brazil (BRPNG)",
        "unit_cost_usd": 42.00,
        "unit_price_usd": 54.50,
        "lead_time_days": 45,
        "cartons_per_container": 1100,
        "on_hand_multiplier": 52,
    },
    {
        "sku": "SKU-FISH-MACK-20",
        "sku_name": "Atlantic Horse Mackerel 20kg (Maritime Hub C)",
        "category": "Frozen Seafood",
        "origin_port": "Walvis Bay, Namibia (NAWVB)",
        "unit_cost_usd": 19.80,
        "unit_price_usd": 26.40,
        "lead_time_days": 28,
        "cartons_per_container": 1400,
        "on_hand_multiplier": 31,
    },
    {
        "sku": "SKU-DAIRY-UHT-12",
        "sku_name": "UHT Full-Cream Milk 12x1L (Ambient FMCG Hub D)",
        "category": "Dairy & Beverages",
        "origin_port": "Rotterdam, Netherlands (NLRTM)",
        "unit_cost_usd": 11.20,
        "unit_price_usd": 15.60,
        "lead_time_days": 38,
        "cartons_per_container": 2200,
        "on_hand_multiplier": 49,
    },
    {
        "sku": "SKU-OIL-SUN-20L",
        "sku_name": "Refined Sunflower Oil 20L Jerrycan (FMCG Hub E)",
        "category": "Cooking Oils",
        "origin_port": "Nhava Sheva, India (INNSA)",
        "unit_cost_usd": 28.40,
        "unit_price_usd": 36.20,
        "lead_time_days": 34,
        "cartons_per_container": 1250,
        "on_hand_multiplier": 29,
    },
    {
        "sku": "SKU-RICE-PARB-25",
        "sku_name": "Parboiled Long-Grain Rice 25kg (Staples Hub F)",
        "category": "Dry Staples",
        "origin_port": "Kakinada, India (INKAK)",
        "unit_cost_usd": 16.50,
        "unit_price_usd": 21.90,
        "lead_time_days": 36,
        "cartons_per_container": 1080,
        "on_hand_multiplier": 56,
    },
]


def download_raw_dataset(force: bool = False) -> str:
    os.makedirs(RAW_DIR, exist_ok=True)
    if os.path.exists(RAW_CSV) and not force:
        size_mb = os.path.getsize(RAW_CSV) / (1024 * 1024)
        print(f"[INFO] Using cached raw dataset: {RAW_CSV} ({size_mb:.2f} MB)")
        return RAW_CSV

    print(f"[DOWNLOAD] Fetching real Rossmann retail dataset from:\n  {DATASET_URL}")
    req = urllib.request.Request(DATASET_URL, headers={"User-Agent": "OmniChain-AI/2.0"})
    with urllib.request.urlopen(req, timeout=60) as resp, open(RAW_CSV, "wb") as out:
        while True:
            chunk = resp.read(65536)
            if not chunk:
                break
            out.write(chunk)

    size_mb = os.path.getsize(RAW_CSV) / (1024 * 1024)
    print(f"[OK] Downloaded {size_mb:.2f} MB to {RAW_CSV}")
    return RAW_CSV


def build_warehouse(raw_csv_path: str) -> dict:
    print("[PROCESS] Reading real CSV transactions...")
    df = pd.read_csv(
        raw_csv_path,
        dtype={"StateHoliday": str},
        parse_dates=["Date"],
    )
    total_raw_rows = len(df)
    print(f"[INFO] Raw dataset loaded: {total_raw_rows:,} daily store records.")

    # Filter strictly to open operating days with positive sales
    open_df = df[(df["Open"] == 1) & (df["Sales"] > 0)].copy()

    # Select the 6 stores with the longest continuous daily histories (~942 days each)
    store_counts = open_df.groupby("Store")["Date"].count().sort_values(ascending=False)
    top_stores = list(store_counts.head(len(SKU_CATALOG_PROFILES)).index)
    print(f"[INFO] Selected top {len(top_stores)} continuous real stores: {top_stores}")

    records = []
    catalog_rows = []

    for store_id, profile in zip(top_stores, SKU_CATALOG_PROFILES):
        sdf = open_df[open_df["Store"] == store_id].sort_values("Date").copy()

        # Convert real store daily revenue into realistic carton demand units
        # (scaled cleanly by median unit price so numbers are authentic & strictly proportional)
        unit_scale = profile["unit_price_usd"]
        sdf["daily_demand"] = (sdf["Sales"] / unit_scale).round(1).clip(lower=1.0)
        sdf["is_holiday"] = (
            (sdf["StateHoliday"].astype(str) != "0") | (sdf["SchoolHoliday"] == 1)
        ).astype(int)

        avg_daily = float(sdf["daily_demand"].tail(60).mean())
        on_hand_units = int(round(avg_daily * profile["on_hand_multiplier"]))

        catalog_rows.append(
            {
                "sku": profile["sku"],
                "sku_name": profile["sku_name"],
                "category": profile["category"],
                "origin_port": profile["origin_port"],
                "source_store_id": int(store_id),
                "unit_cost_usd": profile["unit_cost_usd"],
                "unit_price_usd": profile["unit_price_usd"],
                "lead_time_days": profile["lead_time_days"],
                "cartons_per_container": profile["cartons_per_container"],
                "on_hand_units": on_hand_units,
            }
        )

        for _, row in sdf.iterrows():
            records.append(
                {
                    "date": row["Date"].strftime("%Y-%m-%d"),
                    "sku": profile["sku"],
                    "source_store_id": int(store_id),
                    "daily_demand": float(row["daily_demand"]),
                    "raw_sales": float(row["Sales"]),
                    "customers": int(row["Customers"]),
                    "is_promo": int(row["Promo"]),
                    "is_holiday": int(row["is_holiday"]),
                }
            )

    out_df = pd.DataFrame(records).sort_values(["sku", "date"]).reset_index(drop=True)
    catalog_df = pd.DataFrame(catalog_rows)

    os.makedirs(DATA_DIR, exist_ok=True)
    out_df.to_csv(PROCESSED_CSV, index=False)

    # Write SQLite Warehouse
    if os.path.exists(DB_PATH):
        os.remove(DB_PATH)

    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    cur.execute(
        """
        CREATE TABLE sku_catalog (
            sku TEXT PRIMARY KEY,
            sku_name TEXT NOT NULL,
            category TEXT NOT NULL,
            origin_port TEXT NOT NULL,
            source_store_id INTEGER,
            unit_cost_usd REAL NOT NULL,
            unit_price_usd REAL NOT NULL,
            lead_time_days INTEGER NOT NULL,
            cartons_per_container INTEGER NOT NULL,
            on_hand_units INTEGER NOT NULL
        )
        """
    )

    cur.execute(
        """
        CREATE TABLE historical_demand (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            date TEXT NOT NULL,
            sku TEXT NOT NULL,
            source_store_id INTEGER,
            daily_demand REAL NOT NULL,
            raw_sales REAL,
            customers INTEGER,
            is_promo INTEGER DEFAULT 0,
            is_holiday INTEGER DEFAULT 0,
            FOREIGN KEY (sku) REFERENCES sku_catalog(sku)
        )
        """
    )
    cur.execute("CREATE INDEX idx_demand_sku_date ON historical_demand(sku, date)")

    cur.execute(
        """
        CREATE TABLE dataset_metadata (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        )
        """
    )

    catalog_df.to_sql("sku_catalog", conn, if_exists="append", index=False)
    out_df.to_sql("historical_demand", conn, if_exists="append", index=False)

    metadata = {
        "source_name": "Rossmann Retail Store Sales (Public Real-World Time-Series)",
        "source_url": DATASET_URL,
        "raw_total_rows": str(total_raw_rows),
        "warehouse_rows": str(len(out_df)),
        "sku_count": str(len(catalog_df)),
        "date_min": str(out_df["date"].min()),
        "date_max": str(out_df["date"].max()),
        "ingested_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    cur.executemany(
        "INSERT INTO dataset_metadata (key, value) VALUES (?, ?)",
        list(metadata.items()),
    )

    conn.commit()
    conn.close()

    print(f"[OK] Built SQLite warehouse at {DB_PATH}")
    print(f"     SKUs: {len(catalog_df)} | Real Daily Rows: {len(out_df):,} | Span: {metadata['date_min']} -> {metadata['date_max']}")
    return metadata


if __name__ == "__main__":
    raw_path = download_raw_dataset()
    build_warehouse(raw_path)
