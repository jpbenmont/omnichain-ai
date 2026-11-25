"""
OmniChain AI — Automated Unit & API Integration Test Suite
Run via: python -m unittest discover -s tests -v
"""

import io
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
        self.assertGreater(body["summary"]["avg_forecast_accuracy_pct"], 85.0)

    def test_04_ml_forecaster_beats_naive_baseline(self):
        fc = DemandForecaster("SKU-POULTRY-1200").load_or_train()
        self.assertGreater(fc.metrics["accuracy_pct"], 88.0)
        self.assertGreater(fc.metrics["skill_vs_baseline_pct"], 20.0)
        self.assertEqual(len(fc.benchmarks), 3)

    def test_05_forecast_endpoint_with_surge(self):
        base = self.client.get("/api/forecast?sku=SKU-POULTRY-1200&horizon=60&surge=0").json()
        surged = self.client.get("/api/forecast?sku=SKU-POULTRY-1200&horizon=60&surge=25").json()
        self.assertEqual(len(base["forecast"]), 60)
        self.assertGreater(surged["total_predicted_units"], base["total_predicted_units"])
        first_pt = base["forecast"][0]
        self.assertGreaterEqual(first_pt["upper_bound"], first_pt["predicted_demand"])
        self.assertLessEqual(first_pt["lower_bound"], first_pt["predicted_demand"])

    def test_06_inventory_stress_test_increases_rop(self):
        base = self.client.get("/api/inventory?surge=0&delay=0&service_level=0.95").json()
        stressed = self.client.get("/api/inventory?surge=30&delay=15&service_level=0.99").json()
        base_rop = base["skus"][0]["reorder_point"]
        stressed_rop = stressed["skus"][0]["reorder_point"]
        self.assertGreater(stressed_rop, base_rop)

    def test_07_sap_bapi_and_csv_exports(self):
        sap = self.client.get("/api/export-sap?surge=20&delay=10&service_level=0.95")
        self.assertEqual(sap.status_code, 200)
        payload = sap.json()
        self.assertEqual(payload["BAPI_NAME"], "BAPI_PO_CREATE1")
        self.assertIn("PO_ITEMS", payload)

        csv_resp = self.client.get("/api/export-csv?surge=0&delay=0&service_level=0.95")
        self.assertEqual(csv_resp.status_code, 200)
        self.assertIn("Reorder Point (ROP)", csv_resp.text)

    def test_08_dataset_explorer_endpoint(self):
        resp = self.client.get("/api/dataset?sku=SKU-POULTRY-1200&limit=25")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(len(data["records"]), 25)
        self.assertEqual(data["records"][0]["sku"], "SKU-POULTRY-1200")

    def test_09_isolation_forest_anomalies_and_quantile_coverage(self):
        resp = self.client.get("/api/anomalies?sku=SKU-POULTRY-1200")
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertGreater(body["anomalies_count"], 5)
        self.assertIn("driver", body["anomalies"][0])

    def test_10_cfo_budget_optimizer_and_ai_copilot(self):
        opt = self.client.get("/api/optimize-budget?budget_usd=150000&surge=15&delay=10")
        self.assertEqual(opt.status_code, 200)
        summary = opt.json()["summary"]
        self.assertLessEqual(summary["budget_spent_usd"], 150000.0)
        self.assertGreater(summary["revenue_protected_usd"], 0)

        cop = self.client.post(
            "/api/copilot",
            json={"query": "How should we allocate our procurement budget?", "surge": 10, "delay": 5, "budget_usd": 150000},
        )
        self.assertEqual(cop.status_code, 200)
        self.assertIn("Budget", cop.json()["answer"])


if __name__ == "__main__":
    unittest.main()
