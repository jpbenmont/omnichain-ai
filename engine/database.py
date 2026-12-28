"""
OmniChain — Parameterized SQLite Warehouse & Real-World CSV Ingestion Layer
Handles database queries, WAL concurrency mode, provenance metadata, monthly rollups,
live stock adjustments, sample CSV generation, and resilient CSV ingestion
(UTF-8-BOM/Latin-1, auto delimiter, DD/MM/YYYY dates, comma/currency strings,
yes/no promo flags, zero-demand day preservation, and calendar-gap reporting).
"""

import csv
import io
import math
import os
import sqlite3
from contextlib import contextmanager
from datetime import date, datetime, timedelta, timezone
from typing import Any, Dict, List, Optional
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH = os.path.join(BASE_DIR, "data", "omnichain.db")


@contextmanager
def get_connection():
    if not os.path.exists(DB_PATH):
        raise FileNotFoundError(
            f"Warehouse database not found at {DB_PATH}. Run 'python scripts/download_data.py' first."
        )
    conn = sqlite3.connect(DB_PATH, timeout=15.0)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.row_factory = sqlite3.Row
    try:
        yield conn
    finally:
        conn.close()


def get_metadata() -> Dict[str, str]:
    with get_connection() as conn:
        rows = conn.execute("SELECT key, value FROM dataset_metadata").fetchall()
        return {r["key"]: r["value"] for r in rows}


def get_all_skus() -> List[Dict[str, Any]]:
    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT c.*, COUNT(h.id) AS record_count,
                   MIN(h.date) AS min_date, MAX(h.date) AS max_date,
                   ROUND(AVG(h.daily_demand), 1) AS mean_daily_demand
            FROM sku_catalog c
            LEFT JOIN historical_demand h ON c.sku = h.sku
            GROUP BY c.sku
            ORDER BY c.sku ASC
            """
        ).fetchall()
        return [dict(r) for r in rows]


def get_sku_info(sku: str) -> Optional[Dict[str, Any]]:
    with get_connection() as conn:
        row = conn.execute(
            "SELECT * FROM sku_catalog WHERE sku = ?", (sku,)
        ).fetchone()
        return dict(row) if row else None


def update_sku_stock(
    sku: str,
    on_hand_units: Optional[int] = None,
    lead_time_days: Optional[int] = None,
) -> Optional[Dict[str, Any]]:
    """Updates live warehouse on-hand stock or transit lead time for an existing SKU."""
    existing = get_sku_info(sku)
    if not existing:
        return None
    new_on_hand = int(on_hand_units) if on_hand_units is not None else int(existing["on_hand_units"])
    new_lt = int(lead_time_days) if lead_time_days is not None else int(existing["lead_time_days"])
    if new_on_hand < 0:
        raise ValueError("on_hand_units cannot be negative.")
    if new_lt < 1 or new_lt > 180:
        raise ValueError("lead_time_days must be between 1 and 180.")

    with get_connection() as conn:
        conn.execute(
            """
            UPDATE sku_catalog
            SET on_hand_units = ?, lead_time_days = ?
            WHERE sku = ?
            """,
            (new_on_hand, new_lt, sku),
        )
        conn.execute(
            "INSERT OR REPLACE INTO dataset_metadata (key, value) VALUES ('last_updated_utc', ?)",
            (datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),),
        )
        conn.commit()
    return get_sku_info(sku)


def delete_custom_sku(sku: str) -> bool:
    """Deletes a user-uploaded custom SKU (source_store_id = 0) and its history."""
    info = get_sku_info(sku)
    if not info:
        return False
    if int(info.get("source_store_id") or 0) != 0:
        raise ValueError("Core Rossmann benchmark SKUs cannot be deleted.")
    with get_connection() as conn:
        conn.execute("DELETE FROM historical_demand WHERE sku = ?", (sku,))
        conn.execute("DELETE FROM sku_catalog WHERE sku = ?", (sku,))
        total_rows = conn.execute("SELECT COUNT(*) FROM historical_demand").fetchone()[0]
        sku_count = conn.execute("SELECT COUNT(*) FROM sku_catalog").fetchone()[0]
        conn.execute("INSERT OR REPLACE INTO dataset_metadata (key, value) VALUES ('warehouse_rows', ?)", (str(total_rows),))
        conn.execute("INSERT OR REPLACE INTO dataset_metadata (key, value) VALUES ('sku_count', ?)", (str(sku_count),))
        conn.execute(
            "INSERT OR REPLACE INTO dataset_metadata (key, value) VALUES ('last_updated_utc', ?)",
            (datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),),
        )
        conn.commit()
    return True


def get_sku_history_df(sku: str) -> pd.DataFrame:
    with get_connection() as conn:
        df = pd.read_sql_query(
            """
            SELECT date, daily_demand, raw_sales, customers, is_promo, is_holiday
            FROM historical_demand
            WHERE sku = ?
            ORDER BY date ASC
            """,
            conn,
            params=(sku,),
        )
    if not df.empty:
        df["date"] = pd.to_datetime(df["date"])
    return df


def get_monthly_demand_totals(months: int = 12) -> List[Dict[str, Any]]:
    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT substr(date, 1, 7) AS ym,
                   ROUND(SUM(daily_demand), 0) AS total_units,
                   ROUND(SUM(daily_demand * c.unit_price_usd), 0) AS total_revenue_usd,
                   COUNT(*) AS days_logged
            FROM historical_demand h
            JOIN sku_catalog c ON h.sku = c.sku
            GROUP BY ym
            ORDER BY ym DESC
            LIMIT ?
            """,
            (months,),
        ).fetchall()
    return [dict(r) for r in reversed(rows)]


def get_sample_records(sku: Optional[str] = None, limit: int = 100) -> List[Dict[str, Any]]:
    limit = max(1, min(limit, 500))
    with get_connection() as conn:
        if sku:
            rows = conn.execute(
                """
                SELECT h.date, h.sku, c.category, h.source_store_id,
                       h.daily_demand, h.raw_sales, h.customers, h.is_promo, h.is_holiday
                FROM historical_demand h
                JOIN sku_catalog c ON h.sku = c.sku
                WHERE h.sku = ?
                ORDER BY h.date DESC
                LIMIT ?
                """,
                (sku, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT h.date, h.sku, c.category, h.source_store_id,
                       h.daily_demand, h.raw_sales, h.customers, h.is_promo, h.is_holiday
                FROM historical_demand h
                JOIN sku_catalog c ON h.sku = c.sku
                ORDER BY h.date DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
    return [dict(r) for r in rows]


def generate_sample_csv_template(days: int = 120) -> str:
    """Generates a ready-to-upload realistic daily demand CSV template (120 days)."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["date", "daily_demand", "is_promo", "is_holiday"])
    start = date(2026, 1, 1)
    for i in range(days):
        d = start + timedelta(days=i)
        dow = d.weekday()
        is_promo = 1 if (dow < 5 and (d.isocalendar()[1] % 2 == 0)) else 0
        is_holiday = 1 if (d.month == 1 and d.day == 1) or (d.month == 4 and d.day == 10) else 0
        seasonal = 1.0 + 0.14 * math.sin(2.0 * math.pi * i / 30.0)
        weekly = 1.18 if dow in (4, 5) else (0.78 if dow == 6 else 1.0)
        promo_lift = 1.24 if is_promo else 1.0
        holiday_lift = 1.32 if is_holiday else 1.0
        demand = round(145.0 * seasonal * weekly * promo_lift * holiday_lift, 1)
        writer.writerow([d.isoformat(), demand, is_promo, is_holiday])
    return buf.getvalue()


def _decode_csv_bytes(csv_bytes: bytes) -> str:
    if csv_bytes.startswith(b"\xef\xbb\xbf"):
        return csv_bytes.decode("utf-8-sig", errors="replace")
    try:
        return csv_bytes.decode("utf-8")
    except UnicodeDecodeError:
        return csv_bytes.decode("cp1252", errors="replace")


def _parse_bool_flag(series: pd.Series) -> pd.Series:
    mapped = series.astype(str).str.strip().str.lower().map(
        {"1": 1, "1.0": 1, "true": 1, "yes": 1, "y": 1, "0": 0, "0.0": 0, "false": 0, "no": 0, "n": 0}
    )
    return mapped.fillna(0).astype(int)


def _parse_dates_smart(series: pd.Series) -> pd.Series:
    s = series.astype(str).str.strip()
    iso_parsed = pd.to_datetime(s, errors="coerce", format="mixed")
    # If DD/MM/YYYY patterns dominate (e.g. 13/01/2026 fails default US order), compare dayfirst
    dayfirst_parsed = pd.to_datetime(s, errors="coerce", dayfirst=True, format="mixed")
    sample_vals = s.head(30).tolist()
    looks_ddmmyyyy = sum(1 for v in sample_vals if "/" in v and len(v.split("/")[0]) <= 2 and v.split("/")[0].isdigit() and int(v.split("/")[0]) > 12) > 0
    if looks_ddmmyyyy or dayfirst_parsed.notna().sum() > iso_parsed.notna().sum():
        return dayfirst_parsed
    return iso_parsed


def ingest_custom_csv(
    csv_bytes: bytes,
    sku_code: str,
    sku_name: str,
    category: str = "Custom Upload",
    origin_port: str = "Custom Supply Hub",
    unit_cost_usd: float = 20.0,
    unit_price_usd: float = 28.0,
    lead_time_days: int = 30,
    on_hand_units: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Ingests messy real-world daily demand CSVs into SQLite with full data-quality diagnostics.
    Preserves legitimate zero-demand days (stockouts / closed days / intermittent demand),
    fills missing calendar dates with 0, aggregates duplicate dates, and reports exact counts.
    """
    text = _decode_csv_bytes(csv_bytes)
    if not text.strip():
        raise ValueError("Uploaded CSV file is empty.")

    sample = text[:2048]
    sep = ","
    if sample.count(";") > sample.count(","):
        sep = ";"
    elif sample.count("\t") > sample.count(","):
        sep = "\t"

    df = pd.read_csv(io.StringIO(text), sep=sep)
    rows_received = len(df)
    df.columns = [c.lstrip("\ufeff").strip().lower().replace(" ", "_") for c in df.columns]

    date_col = next((c for c in ["date", "order_date", "ds", "timestamp", "day"] if c in df.columns), None)
    demand_col = next(
        (c for c in ["daily_demand", "demand", "units_sold", "quantity", "qty", "sales", "units", "y"] if c in df.columns),
        None,
    )
    if not date_col or not demand_col:
        raise ValueError(
            "CSV must contain a date column ('date', 'order_date', 'ds') and a numeric demand column "
            "('daily_demand', 'demand', 'units_sold', 'quantity', 'qty', or 'sales')."
        )

    clean = pd.DataFrame()
    clean["date"] = _parse_dates_smart(df[date_col]).dt.normalize()
    raw_demand_str = (
        df[demand_col]
        .astype(str)
        .str.replace(r"[,$€£₹\s]", "", regex=True)
    )
    clean["daily_demand"] = pd.to_numeric(raw_demand_str, errors="coerce")
    promo_col = next((c for c in ["is_promo", "promo", "promotion"] if c in df.columns), None)
    hol_col = next((c for c in ["is_holiday", "holiday", "state_holiday"] if c in df.columns), None)
    clean["is_promo"] = _parse_bool_flag(df[promo_col]) if promo_col else 0
    clean["is_holiday"] = _parse_bool_flag(df[hol_col]) if hol_col else 0

    before_drop = len(clean)
    clean = clean.dropna(subset=["date", "daily_demand"])
    # Reject negative demand (returns/typos) while PRESERVING real zero-demand days!
    clean = clean[clean["daily_demand"] >= 0]
    invalid_dropped = int(before_drop - len(clean))

    if clean.empty:
        raise ValueError("No valid date/demand rows remained after cleaning.")

    unique_dates_before_agg = len(clean)
    clean = (
        clean.groupby("date", as_index=False)
        .agg({"daily_demand": "sum", "is_promo": "max", "is_holiday": "max"})
        .sort_values("date")
    )
    duplicates_aggregated = int(unique_dates_before_agg - len(clean))

    # Fill missing calendar days with 0 demand if gaps are modest (<= 4x observed rows)
    full_range = pd.date_range(clean["date"].min(), clean["date"].max(), freq="D")
    missing_dates_filled = 0
    if len(full_range) > len(clean) and len(full_range) <= max(len(clean) * 4, 400):
        missing_dates_filled = int(len(full_range) - len(clean))
        clean = (
            clean.set_index("date")
            .reindex(full_range, fill_value=0)
            .rename_axis("date")
            .reset_index()
        )

    zero_demand_days = int((clean["daily_demand"] == 0).sum())
    if len(clean) < 60:
        raise ValueError(f"Need at least 60 daily records for time-series training (found {len(clean)}).")
    if float(clean["daily_demand"].sum()) <= 0:
        raise ValueError("Demand column sums to zero across all rows; cannot train a forecaster.")

    clean_sku = "".join(ch if ch.isalnum() or ch in "-_" else "-" for ch in sku_code.strip().upper())
    if not clean_sku:
        raise ValueError("Invalid SKU code.")

    avg_daily = float(clean["daily_demand"].tail(30).mean())
    computed_on_hand = int(on_hand_units) if on_hand_units is not None else int(round(avg_daily * lead_time_days * 0.9))

    with get_connection() as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO sku_catalog
            (sku, sku_name, category, origin_port, source_store_id, unit_cost_usd,
             unit_price_usd, lead_time_days, cartons_per_container, on_hand_units)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                clean_sku,
                sku_name.strip() or clean_sku,
                category.strip() or "Custom Upload",
                origin_port.strip() or "Custom Supply Hub",
                0,
                float(unit_cost_usd),
                float(unit_price_usd),
                int(lead_time_days),
                1200,
                computed_on_hand,
            ),
        )
        conn.execute("DELETE FROM historical_demand WHERE sku = ?", (clean_sku,))

        rows_to_insert = [
            (
                r["date"].strftime("%Y-%m-%d"),
                clean_sku,
                0,
                round(float(r["daily_demand"]), 2),
                round(float(r["daily_demand"]) * float(unit_price_usd), 2),
                0,
                int(r["is_promo"]),
                int(r["is_holiday"]),
            )
            for _, r in clean.iterrows()
        ]
        conn.executemany(
            """
            INSERT INTO historical_demand
            (date, sku, source_store_id, daily_demand, raw_sales, customers, is_promo, is_holiday)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows_to_insert,
        )

        total_rows = conn.execute("SELECT COUNT(*) FROM historical_demand").fetchone()[0]
        sku_count = conn.execute("SELECT COUNT(*) FROM sku_catalog").fetchone()[0]
        conn.execute("INSERT OR REPLACE INTO dataset_metadata (key, value) VALUES ('warehouse_rows', ?)", (str(total_rows),))
        conn.execute("INSERT OR REPLACE INTO dataset_metadata (key, value) VALUES ('sku_count', ?)", (str(sku_count),))
        conn.execute(
            "INSERT OR REPLACE INTO dataset_metadata (key, value) VALUES ('last_updated_utc', ?)",
            (datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),),
        )
        conn.commit()

    return {
        "sku": clean_sku,
        "sku_name": sku_name.strip() or clean_sku,
        "rows_ingested": len(rows_to_insert),
        "date_min": clean["date"].min().strftime("%Y-%m-%d"),
        "date_max": clean["date"].max().strftime("%Y-%m-%d"),
        "avg_daily_demand": round(avg_daily, 1),
        "data_quality": {
            "delimiter_detected": repr(sep),
            "rows_received": rows_received,
            "invalid_rows_dropped": invalid_dropped,
            "duplicates_aggregated": duplicates_aggregated,
            "missing_dates_filled": missing_dates_filled,
            "zero_demand_days": zero_demand_days,
        },
    }
