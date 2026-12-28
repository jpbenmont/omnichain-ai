"""
OmniChain — Automated Unit & FastAPI Integration Test Suite
Run via: python -m unittest discover -s tests -v
"""

import os
import sys
import unittest
from fastapi.testclient import TestClient

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from app import app
from engine.database import get_all_skus, get_metadata
from engine.forecaster import DemandForecaster


class TestOmniChainAI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def test_01_warehouse_loaded_with_real_rossmann_data(self):
        meta = get_metadata()
        self.assertIn("Rossmann", meta.get("source_name", ""))
        self.assertGreaterEqual(int(meta.get("warehouse_rows", 0)), 5000)
        skus = get_all_skus()
        self.assertGreaterEqual(len(skus), 6)

    def test_02_health_endpoint(self):
        resp = self.client.get("/api/health")
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["status"], "healthy")
        self.assertGreaterEqual(body["warehouse_rows"], 5000)

    def test_03_overview_payload_completeness(self):
        resp = self.client.get("/api/overview")
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertIn("summary", body)
        self.assertIn("demand_outlook", body)
        self.assertGreaterEqual(len(body["demand_outlook"]), 10)
        self.assertIn("total_revenue_usd", body["demand_outlook"][0])
        self.assertLess(body["summary"]["avg_forecast_wape_pct"], 25.0)
        self.assertIn("avg_forecast_bias_pct", body["summary"])
        self.assertIn("abc_xyz", body["skus"][0])

    def test_04_ml_forecaster_4_benchmarks_and_cv(self):
        fc = DemandForecaster("SKU-POULTRY-1200").load_or_train()
        self.assertLess(fc.metrics["wape_pct"], 20.0)
        self.assertLess(fc.metrics["cv_wape_pct"], 25.0)
        self.assertIn("bias_pct", fc.metrics)
        self.assertGreater(fc.metrics["mpiw"], 0.0)
        self.assertGreater(fc.metrics["pinball_loss_p95"], 0.0)
        self.assertEqual(fc.metrics["cv_folds"], 3)
        self.assertGreater(fc.metrics["skill_vs_baseline_pct"], 15.0)
        self.assertEqual(len(fc.benchmarks), 4)

    def test_05_forecast_endpoint_monotonic_quantiles_and_surge(self):
        base = self.client.get("/api/forecast?sku=SKU-POULTRY-1200&horizon=60&surge=0").json()
        surged = self.client.get("/api/forecast?sku=SKU-POULTRY-1200&horizon=60&surge=25").json()
        self.assertEqual(len(base["forecast"]), 60)
        self.assertGreater(surged["total_predicted_units"], base["total_predicted_units"])
        for pt in base["forecast"]:
            self.assertGreaterEqual(pt["upper_bound"], pt["predicted_demand"])
            self.assertLessEqual(pt["lower_bound"], pt["predicted_demand"])

    def test_06_inventory_stress_test_and_abc_xyz(self):
        base = self.client.get("/api/inventory?surge=0&delay=0&service_level=0.95").json()
        stressed = self.client.get("/api/inventory?surge=30&delay=15&service_level=0.99").json()
        base_rop = base["skus"][0]["reorder_point"]
        stressed_rop = stressed["skus"][0]["reorder_point"]
        self.assertGreater(stressed_rop, base_rop)
        self.assertIn(base["skus"][0]["abc_class"], ("A", "B", "C"))
        self.assertIn(base["skus"][0]["xyz_class"], ("X", "Y", "Z"))

    def test_07_sap_bapi_and_csv_exports(self):
        sap = self.client.get("/api/export-sap?surge=20&delay=10&service_level=0.95")
        self.assertEqual(sap.status_code, 200)
        payload = sap.json()
        self.assertEqual(payload["BAPI_NAME"], "BAPI_PO_CREATE1")
        self.assertIn("PO_ITEMS", payload)

        csv_resp = self.client.get("/api/export-csv?surge=0&delay=0&service_level=0.95")
        self.assertEqual(csv_resp.status_code, 200)
        self.assertIn("ABC-XYZ", csv_resp.text)

    def test_08_dataset_explorer_and_sample_template(self):
        resp = self.client.get("/api/dataset?sku=SKU-POULTRY-1200&limit=25")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(len(data["records"]), 25)
        self.assertEqual(data["records"][0]["sku"], "SKU-POULTRY-1200")

        tpl = self.client.get("/api/sample-csv")
        self.assertEqual(tpl.status_code, 200)
        self.assertIn("date,daily_demand,is_promo,is_holiday", tpl.text)

    def test_09_isolation_forest_anomalies(self):
        resp = self.client.get("/api/anomalies?sku=SKU-POULTRY-1200")
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertGreater(body["anomalies_count"], 5)
        self.assertIn("driver", body["anomalies"][0])

    def test_10_exact_knapsack_budget_optimizer_and_copilot(self):
        opt = self.client.get("/api/optimize-budget?budget_usd=150000&surge=15&delay=10")
        self.assertEqual(opt.status_code, 200)
        body = opt.json()
        self.assertIn("Knapsack", body["solver"])
        self.assertLessEqual(body["summary"]["budget_spent_usd"], 150000.0)
        self.assertGreater(body["summary"]["revenue_protected_usd"], 0)

        cop = self.client.post(
            "/api/copilot",
            json={"query": "How should we allocate our procurement budget?", "surge": 10, "delay": 5, "budget_usd": 150000},
        )
        self.assertEqual(cop.status_code, 200)
        self.assertIn("Knapsack", cop.json()["answer"])

        cop_sku = self.client.post(
            "/api/copilot",
            json={"query": "Give me status on poultry", "surge": 0, "delay": 0, "budget_usd": 200000},
        )
        self.assertEqual(cop_sku.status_code, 200)
        self.assertIn("SKU-POULTRY-1200", cop_sku.json()["answer"])

    def test_11_live_stock_adjustment_persists_and_restores(self):
        skus_before = self.client.get("/api/skus").json()["skus"]
        poultry = next(s for s in skus_before if s["sku"] == "SKU-POULTRY-1200")
        orig_stock = poultry["on_hand_units"]
        orig_lt = poultry["lead_time_days"]

        patch_res = self.client.patch(
            "/api/skus/SKU-POULTRY-1200",
            json={"on_hand_units": orig_stock + 500, "lead_time_days": orig_lt},
        )
        self.assertEqual(patch_res.status_code, 200)
        self.assertEqual(patch_res.json()["sku"]["on_hand_units"], orig_stock + 500)

        # Restore original stock cleanly
        restore_res = self.client.patch(
            "/api/skus/SKU-POULTRY-1200",
            json={"on_hand_units": orig_stock, "lead_time_days": orig_lt},
        )
        self.assertEqual(restore_res.status_code, 200)

    def test_12_custom_csv_upload_train_and_cleanup(self):
        csv_text = self.client.get("/api/sample-csv").text.encode("utf-8")
        up = self.client.post(
            "/api/upload-csv",
            files={"file": ("test_upload.csv", csv_text, "text/csv")},
            data={
                "sku_code": "SKU-TEST-TMP",
                "sku_name": "Temp Test SKU",
                "category": "Test Category",
                "origin_port": "Jebel Ali (AEJEA)",
                "unit_cost_usd": "18.0",
                "unit_price_usd": "26.0",
                "lead_time_days": "25",
            },
        )
        self.assertEqual(up.status_code, 200)
        self.assertLess(up.json()["metrics"]["wape_pct"], 25.0)

        dl = self.client.delete("/api/skus/SKU-TEST-TMP")
        self.assertEqual(dl.status_code, 200)
        model_file = os.path.join(ROOT, "models", "SKU-TEST-TMP.joblib")
        if os.path.exists(model_file):
            os.remove(model_file)

    def test_13_upload_validation_and_request_id_header(self):
        bad = self.client.post(
            "/api/upload-csv",
            files={"file": ("bad.txt", b"not csv", "text/plain")},
            data={"sku_code": "SKU-BAD", "sku_name": "Bad"},
        )
        self.assertEqual(bad.status_code, 400)

        empty = self.client.post(
            "/api/upload-csv",
            files={"file": ("empty.csv", b"", "text/csv")},
            data={"sku_code": "SKU-EMPTY", "sku_name": "Empty"},
        )
        self.assertEqual(empty.status_code, 400)

        huge = self.client.post(
            "/api/upload-csv",
            files={"file": ("huge.csv", b"a" * (5 * 1024 * 1024 + 16), "text/csv")},
            data={"sku_code": "SKU-HUGE", "sku_name": "Huge"},
        )
        self.assertEqual(huge.status_code, 413)

        h = self.client.get("/api/health")
        self.assertTrue(len(h.headers.get("X-Request-ID", "")) >= 8)

    def test_14_real_world_messy_csv_with_zeros_bom_semicolon_dayfirst_and_dupes(self):
        from datetime import date, timedelta

        lines = ["\ufeffDate;Qty;Promo;Holiday"]
        start = date(2026, 1, 1)
        for i in range(95):
            d = start + timedelta(days=i)
            if i == 15:
                continue  # intentional missing calendar date (must be filled with 0)
            ds = d.strftime("%d/%m/%Y")
            if i % 10 == 0:
                val = "0"  # real zero-demand day (must be preserved without exploding MAPE)
            elif i % 7 == 0:
                val = f'"{1100 + i}"'
            else:
                val = f"{120 + (i % 9) * 15:,}"
            promo = "Yes" if i % 4 == 0 else "No"
            lines.append(f"{ds};{val};{promo};No")
            if i == 20:
                # Duplicate date row (must aggregate cleanly)
                lines.append(f"{ds};50;Yes;No")
        # Negative typo row (must drop cleanly & count in data_quality)
        lines.append("10/04/2026;-25;No;No")

        payload = ("\n".join(lines)).encode("utf-8")
        try:
            up = self.client.post(
                "/api/upload-csv",
                files={"file": ("messy_eu_excel.csv", payload, "text/csv")},
                data={
                    "sku_code": "SKU-REAL-TEST",
                    "sku_name": "Messy Real CSV Test",
                    "category": "Test",
                    "origin_port": "Bengaluru Hub",
                    "unit_cost_usd": "10.0",
                    "unit_price_usd": "18.0",
                    "lead_time_days": "14",
                },
            )
            self.assertEqual(up.status_code, 200, up.text)
            body = up.json()
            dq = body["ingestion"]["data_quality"]
            self.assertEqual(dq["invalid_rows_dropped"], 1)
            self.assertEqual(dq["duplicates_aggregated"], 1)
            self.assertEqual(dq["missing_dates_filled"], 1)
            self.assertGreaterEqual(dq["zero_demand_days"], 10)
            # Safe MAPE must NOT explode to 1e16 on zero-demand days!
            self.assertLess(body["metrics"]["mape"], 200.0)
            self.assertIn("wape_pct", body["metrics"])
            self.assertIn("bias_pct", body["metrics"])
        finally:
            self.client.delete("/api/skus/SKU-REAL-TEST")
            model_file = os.path.join(ROOT, "models", "SKU-REAL-TEST.joblib")
            if os.path.exists(model_file):
                os.remove(model_file)


if __name__ == "__main__":
    unittest.main()
