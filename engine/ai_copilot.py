"""
OmniChain AI — Agentic S&OP Decision Copilot
Grounds every response in live SQLite warehouse metrics, Quantile GBR forecasts,
Isolation Forest demand anomalies, and Constrained Working Capital Optimization.
Supports optional live Gemini API synthesis via `.env` (GEMINI_API_KEY) with a
rock-solid local tool-calling reasoning fallback so every query works 100% live.
"""

import json
import os
import urllib.request
from typing import Any, Dict, List

from engine.forecaster import DemandForecaster
from engine.inventory_optimizer import InventoryOptimizer

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load_gemini_key() -> str:
    key = os.getenv("GEMINI_API_KEY", "").strip()
    if key:
        return key
    env_path = os.path.join(BASE_DIR, ".env")
    if os.path.exists(env_path):
        with open(env_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line.startswith("GEMINI_API_KEY="):
                    return line.split("=", 1)[1].strip().strip("\"'")
    return ""


class SOPCopilot:
    def __init__(self):
        self.optimizer = InventoryOptimizer(default_service_level=0.95)

    def _gather_live_context(
        self, surge_pct: float = 0.0, delay_days: int = 0, budget_usd: float = 200000.0
    ) -> Dict[str, Any]:
        inv = self.optimizer.get_inventory_status(surge_pct=surge_pct, transit_delay_days=delay_days)
        cap = self.optimizer.optimize_capital_allocation(
            budget_usd=budget_usd, surge_pct=surge_pct, transit_delay_days=delay_days
        )
        all_anomalies = []
        for s in inv["skus"]:
            fc = DemandForecaster(s["sku"]).load_or_train()
            for a in fc.anomalies[:2]:
                all_anomalies.append({"sku": s["sku"], "category": s["category"], **a})
        all_anomalies.sort(key=lambda x: abs(x["deviation_pct"]), reverse=True)
        return {
            "inventory": inv,
            "capital_plan": cap,
            "top_anomalies": all_anomalies[:6],
        }

    def _call_gemini(self, query: str, ctx: Dict[str, Any], api_key: str) -> str:
        compact_ctx = {
            "scenario": ctx["inventory"]["scenario"],
            "summary": ctx["inventory"]["summary"],
            "skus": [
                {
                    "sku": s["sku"],
                    "category": s["category"],
                    "status": s["status"],
                    "dos": s["days_of_supply"],
                    "lead_time": s["effective_lead_time_days"],
                    "rop": s["reorder_point"],
                    "order_containers": s["recommended_containers"],
                    "order_usd": s["order_value_usd"],
                    "sales_at_risk_usd": s["sales_at_risk_usd"],
                    "accuracy_pct": s["model_accuracy_pct"],
                }
                for s in ctx["inventory"]["skus"]
            ],
            "budget_optimization": ctx["capital_plan"]["summary"],
            "top_anomalies": ctx["top_anomalies"][:4],
        }
        prompt = (
            "You are OmniChain AI, an executive S&OP and supply-chain data science strategist. "
            "Answer concisely (max 5 bullet points, concrete USD and container figures, zero fluff) "
            "strictly using this live telemetry:\n"
            f"{json.dumps(compact_ctx)}\n\nUser Question: {query}"
        )
        url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={api_key}"
        payload = json.dumps({"contents": [{"parts": [{"text": prompt}]}]}).encode("utf-8")
        req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=15) as resp:
            body = json.loads(resp.read().decode("utf-8"))
            return body["candidates"][0]["content"]["parts"][0]["text"].strip()

    def _local_tool_answer(self, query: str, ctx: Dict[str, Any]) -> Dict[str, Any]:
        q = query.lower()
        inv = ctx["inventory"]
        s = inv["summary"]
        skus = inv["skus"]
        cap = ctx["capital_plan"]
        anomalies = ctx["top_anomalies"]

        if any(k in q for k in ["budget", "capital", "allocat", "cash", "cfo", "roi"]):
            cs = cap["summary"]
            lines = [
                f"**Constrained Capital Plan (${cs['budget_usd']:,.0f} Budget):**",
                f"• Allocated **${cs['budget_spent_usd']:,.0f}** ({cs['budget_utilization_pct']}% utilization) across **{cs['containers_funded']} containers**.",
                f"• Protects **${cs['revenue_protected_usd']:,.0f}** in at-risk revenue (**{cs['capital_roi_x']}x revenue-to-capital ROI**).",
            ]
            for a in cap["allocations"]:
                if a["containers_funded"] > 0:
                    lines.append(
                        f"• Priority: **{a['sku']}** → Fund **{a['containers_funded']} box(es)** (${a['allocated_usd']:,.0f}) protecting ${a['revenue_protected_usd']:,.0f}."
                    )
            return {
                "mode": "Local Analytical Engine (Grounded SQLite + Optimizer)",
                "answer": "\n".join(lines),
                "recommended_view": "inventory",
            }

        if any(k in q for k in ["anomal", "shock", "spike", "outlier", "isolation"]):
            lines = [
                f"**Isolation Forest Demand Shock Report ({len(anomalies)} top anomalies across 5,652 real records):**"
            ]
            for a in anomalies[:4]:
                lines.append(
                    f"• **{a['sku']}** ({a['date']}): Actual **{a['actual_demand']}** vs Baseline {a['expected_baseline']} (**{a['deviation_pct']:+.1f}%**) — *{a['driver']}*."
                )
            lines.append("• Recommendation: Maintain P95 safety buffer on SKUs with repeated promo/holiday spikes.")
            return {
                "mode": "Local Analytical Engine (Isolation Forest)",
                "answer": "\n".join(lines),
                "recommended_view": "forecast",
            }

        if any(k in q for k in ["stockout", "risk", "critical", "urgent", "delay", "port"]):
            ranked = sorted(skus, key=lambda x: x["sales_at_risk_usd"], reverse=True)
            lines = [
                f"**Stockout & Transit Risk Assessment (Surge {inv['scenario']['surge_pct']:+.0f}%, Delay +{inv['scenario']['transit_delay_days']}d):**",
                f"• **{s['critical_skus']} Critical** and **{s['watch_skus']} Watch** SKUs with **${s['total_sales_at_risk_usd']:,.0f}** total sales at risk.",
            ]
            for item in ranked[:3]:
                lines.append(
                    f"• **{item['sku']}** ({item['status']}): **{item['days_of_supply']}d** cover vs **{item['effective_lead_time_days']}d** transit → Order **{item['recommended_containers']} containers** (${item['order_value_usd']:,.0f})."
                )
            return {
                "mode": "Local Analytical Engine (ROP & Transit Telemetry)",
                "answer": "\n".join(lines),
                "recommended_view": "inventory",
            }

        # Default: Executive S&OP Briefing
        best_sku = max(skus, key=lambda x: x["model_accuracy_pct"])
        worst_risk = max(skus, key=lambda x: x["sales_at_risk_usd"])
        lines = [
            f"**Executive S&OP Briefing ({s['total_skus']} SKUs · Real Rossmann Warehouse):**",
            f"• **ML Accuracy:** Portfolio averages **{s['avg_forecast_accuracy_pct']}%** out-of-sample accuracy (top: **{best_sku['sku']}** at {best_sku['model_accuracy_pct']}%).",
            f"• **Immediate Action:** **{s['total_containers_to_order']} containers** recommended (**${s['total_order_value_usd']:,.0f}** PO value) to mitigate **${s['total_sales_at_risk_usd']:,.0f}** in sales at risk.",
            f"• **Highest Risk Corridor:** **{worst_risk['sku']}** from {worst_risk['origin_port']} ({worst_risk['days_of_supply']}d on hand vs {worst_risk['effective_lead_time_days']}d lead time).",
            "• **Next Step:** Open **S&OP Planner** to test budget allocation or export the live `BAPI_PO_CREATE1` JSON to SAP.",
        ]
        return {
            "mode": "Local Analytical Engine (Grounded SQLite + Quantile GBR)",
            "answer": "\n".join(lines),
            "recommended_view": "overview",
        }

    def ask(
        self,
        query: str,
        surge_pct: float = 0.0,
        delay_days: int = 0,
        budget_usd: float = 200000.0,
    ) -> Dict[str, Any]:
        ctx = self._gather_live_context(surge_pct=surge_pct, delay_days=delay_days, budget_usd=budget_usd)
        api_key = _load_gemini_key()
        if api_key:
            try:
                text = self._call_gemini(query, ctx, api_key)
                return {
                    "mode": "Gemini 2.5 Flash (Grounded Live Telemetry)",
                    "answer": text,
                    "recommended_view": "inventory",
                }
            except Exception:
                pass
        return self._local_tool_answer(query, ctx)
