"""
OmniChain — Demand Forecasting & Inventory Planning API
Serves WAPE/Bias/Quantile GBR time-series forecasting (trained on public Rossmann
retail data mapped to illustrative SKUs), Isolation Forest anomaly flagging,
ABC-XYZ inventory policies, 0/1 DP Knapsack budget allocation, CSV upload,
and ERP-format JSON/CSV exports (no live SAP connection).
"""

from contextlib import asynccontextmanager
import logging
import os
import time
import uuid
from typing import Optional
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("omnichain")

MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_MB", "5")) * 1024 * 1024
DEFAULT_ORIGINS = "http://127.0.0.1:8000,http://localhost:8000"
ALLOWED_ORIGINS = [
    o.strip() for o in os.getenv("ALLOWED_ORIGINS", DEFAULT_ORIGINS).split(",") if o.strip()
]

from engine.database import (
    DB_PATH,
    delete_custom_sku,
    generate_sample_csv_template,
    get_all_skus,
    get_metadata,
    get_sample_records,
    get_sku_info,
    ingest_custom_csv,
    update_sku_stock,
)
from engine.forecaster import DemandForecaster, invalidate_model_cache, train_all_models
from engine.inventory_optimizer import InventoryOptimizer
from engine.ai_copilot import SOPCopilot

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, "static")
os.makedirs(STATIC_DIR, exist_ok=True)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    if not os.path.exists(DB_PATH):
        from scripts.download_data import build_warehouse, download_raw_dataset

        raw_path = download_raw_dataset()
        build_warehouse(raw_path)
    train_all_models(force=False)
    yield


app = FastAPI(
    title="OmniChain — Demand Forecasting & Inventory Planning API",
    description=(
        "Time-series forecasting (Quantile GBR + conformal intervals), WAPE/Bias/Pinball/PICP/MPIW evaluation, "
        "Isolation Forest anomaly flags, and 0/1 DP Knapsack budget allocation. "
        "Demo SKUs map public Rossmann retail store series to illustrative items."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)


@app.middleware("http")
async def request_logging_middleware(request: Request, call_next):
    request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:8]
    start = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = round((time.perf_counter() - start) * 1000.0, 1)
    response.headers["X-Request-ID"] = request_id
    if request.url.path.startswith("/api/"):
        logger.info("%s %s -> %s (%.1fms) [rid=%s]", request.method, request.url.path, response.status_code, elapsed_ms, request_id)
    return response

optimizer = InventoryOptimizer(default_service_level=0.95)
copilot = SOPCopilot()


class RetrainRequest(BaseModel):
    sku: str = "SKU-POULTRY-1200"


class CopilotRequest(BaseModel):
    query: str = Field(..., min_length=1)
    surge: float = 0.0
    delay: int = 0
    budget_usd: float = 200000.0


class StockUpdateRequest(BaseModel):
    on_hand_units: Optional[int] = Field(None, ge=0, le=10000000)
    lead_time_days: Optional[int] = Field(None, ge=1, le=180)


@app.get("/api/health")
def health_check():
    skus = [s["sku"] for s in get_all_skus()]
    meta = get_metadata()
    return {
        "status": "healthy",
        "service": "OmniChain",
        "version": "1.0.0",
        "sku_count": len(skus),
        "skus": skus,
        "dataset_source": meta.get("source_name", "SQLite Warehouse"),
        "warehouse_rows": int(meta.get("warehouse_rows", 0)),
    }


@app.get("/api/overview")
def get_overview():
    try:
        return optimizer.get_overview_payload()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/api/skus")
def list_skus():
    return {"skus": get_all_skus()}


@app.patch("/api/skus/{sku}")
def patch_sku_stock(sku: str, req: StockUpdateRequest):
    try:
        updated = update_sku_stock(
            sku=sku,
            on_hand_units=req.on_hand_units,
            lead_time_days=req.lead_time_days,
        )
        if not updated:
            raise HTTPException(status_code=404, detail=f"SKU '{sku}' not found.")
        return {"status": "updated", "sku": updated}
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.delete("/api/skus/{sku}")
def remove_custom_sku(sku: str):
    try:
        ok = delete_custom_sku(sku)
        if not ok:
            raise HTTPException(status_code=404, detail=f"SKU '{sku}' not found.")
        invalidate_model_cache(sku)
        return {"status": "deleted", "sku": sku}
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/api/forecast")
def get_forecast(
    sku: str = Query("SKU-POULTRY-1200"),
    horizon: int = Query(90, ge=7, le=180),
    surge: float = Query(0.0, ge=-50.0, le=100.0),
):
    info = get_sku_info(sku)
    if not info:
        raise HTTPException(status_code=404, detail=f"SKU '{sku}' not found.")
    try:
        forecaster = DemandForecaster(sku)
        result = forecaster.predict_future(horizon_days=horizon, demand_surge_pct=surge)
        result["sku_info"] = info
        return result
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/api/inventory")
def get_inventory(
    surge: float = Query(0.0, ge=-50.0, le=100.0),
    delay: int = Query(0, ge=0, le=60),
    service_level: float = Query(0.95, ge=0.90, le=0.99),
):
    try:
        return optimizer.get_inventory_status(
            surge_pct=surge,
            transit_delay_days=delay,
            service_level=service_level,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/api/anomalies")
def get_anomalies(sku: str = Query("SKU-POULTRY-1200")):
    if not get_sku_info(sku):
        raise HTTPException(status_code=404, detail=f"SKU '{sku}' not found.")
    fc = DemandForecaster(sku).load_or_train()
    return {
        "sku": sku,
        "anomalies_count": len(fc.anomalies),
        "anomalies": fc.anomalies,
    }


@app.get("/api/optimize-budget")
def optimize_budget(
    budget_usd: float = Query(200000.0, ge=10000.0, le=5000000.0),
    surge: float = Query(0.0, ge=-50.0, le=100.0),
    delay: int = Query(0, ge=0, le=60),
    service_level: float = Query(0.95, ge=0.90, le=0.99),
):
    try:
        return optimizer.optimize_capital_allocation(
            budget_usd=budget_usd,
            surge_pct=surge,
            transit_delay_days=delay,
            service_level=service_level,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/copilot")
def ask_copilot(req: CopilotRequest):
    try:
        return copilot.ask(
            query=req.query,
            surge_pct=req.surge,
            delay_days=req.delay,
            budget_usd=req.budget_usd,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/retrain")
def retrain_model(req: RetrainRequest):
    if not get_sku_info(req.sku):
        raise HTTPException(status_code=404, detail=f"SKU '{req.sku}' not found.")
    try:
        forecaster = DemandForecaster(req.sku)
        metrics = forecaster.train()
        return {
            "status": "retrained",
            "sku": req.sku,
            "metrics": metrics,
            "benchmarks": forecaster.benchmarks,
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/api/dataset")
def inspect_dataset(
    sku: Optional[str] = Query(None),
    limit: int = Query(80, ge=1, le=500),
):
    try:
        return {
            "metadata": get_metadata(),
            "skus": get_all_skus(),
            "records": get_sample_records(sku=sku, limit=limit),
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/api/sample-csv")
def download_sample_csv():
    return PlainTextResponse(
        content=generate_sample_csv_template(days=120),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=omnichain_sample_demand_120d.csv"},
    )


@app.post("/api/upload-csv")
async def upload_custom_csv(
    file: UploadFile = File(...),
    sku_code: str = Form(...),
    sku_name: str = Form(...),
    category: str = Form("Custom Upload"),
    origin_port: str = Form("Custom Supply Hub"),
    unit_cost_usd: float = Form(20.0),
    unit_price_usd: float = Form(28.0),
    lead_time_days: int = Form(30),
):
    try:
        safe_name = os.path.basename(file.filename or "")
        if os.path.splitext(safe_name)[1].lower() != ".csv":
            raise HTTPException(status_code=400, detail="Only .csv files are supported.")
        raw_bytes = await file.read()
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Uploaded CSV file is empty.")
        if len(raw_bytes) > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"CSV exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)} MB upload limit.",
            )
        ingested = ingest_custom_csv(
            csv_bytes=raw_bytes,
            sku_code=sku_code,
            sku_name=sku_name,
            category=category,
            origin_port=origin_port,
            unit_cost_usd=unit_cost_usd,
            unit_price_usd=unit_price_usd,
            lead_time_days=lead_time_days,
        )
        forecaster = DemandForecaster(ingested["sku"])
        metrics = forecaster.train()
        return {
            "status": "ingested_and_trained",
            "ingestion": ingested,
            "metrics": metrics,
        }
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except HTTPException:
        raise
    except Exception:
        logger.exception("Failed to ingest/train uploaded CSV '%s'", file.filename)
        raise HTTPException(status_code=500, detail="Failed to ingest or train uploaded CSV.")


@app.get("/api/export-sap")
def export_sap_bapi(
    surge: float = Query(0.0, ge=-50.0, le=100.0),
    delay: int = Query(0, ge=0, le=60),
    service_level: float = Query(0.95, ge=0.90, le=0.99),
):
    try:
        return optimizer.generate_sap_bapi_payload(
            surge_pct=surge,
            transit_delay_days=delay,
            service_level=service_level,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/api/export-csv")
def export_replenishment_csv(
    surge: float = Query(0.0, ge=-50.0, le=100.0),
    delay: int = Query(0, ge=0, le=60),
    service_level: float = Query(0.95, ge=0.90, le=0.99),
):
    try:
        csv_text = optimizer.generate_replenishment_csv(
            surge_pct=surge,
            transit_delay_days=delay,
            service_level=service_level,
        )
        return PlainTextResponse(
            content=csv_text,
            media_type="text/csv",
            headers={"Content-Disposition": "attachment; filename=omnichain_replenishment_plan.csv"},
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/")
def serve_root():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


if __name__ == "__main__":
    port = int(os.getenv("PORT", "8000"))
    host = os.getenv("HOST", "127.0.0.1")
    reload_flag = os.getenv("UVICORN_RELOAD", "false").lower() == "true"
    logger.info("Starting OmniChain API v1.0.0 on http://%s:%s (docs: /docs)", host, port)
    uvicorn.run("app:app", host=host, port=port, reload=reload_flag)
