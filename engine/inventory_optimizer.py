"""
OmniChain AI — S&OP Inventory Optimizer & Enterprise ERP Exporter
Computes Safety Stock, Reorder Points (ROP), Economic Order Quantity (EOQ),
Days of Supply (DOS), Working Capital exposure, Executive Overview rollups,
and SAP S/4HANA BAPI_PO_CREATE1 Purchase Order payloads.
"""

import csv
import io
import math
from datetime import datetime, timezone
from typing import Any, Dict, List
import numpy as np

from engine.database import (
    get_all_skus,
    get_metadata,
    get_monthly_demand_totals,
    get_sku_history_df,
)
from engine.forecaster import DemandForecaster

Z_SCORES = {
    0.90: 1.282,
    0.95: 1.645,
    0.98: 2.054,
    0.99: 2.326,
}


class InventoryOptimizer:
    def __init__(self, default_service_level: float = 0.95):
        self.default_service_level = default_service_level

    @staticmethod
    def _z_for_service_level(service_level: float) -> float:
        closest = min(Z_SCORES.keys(), key=lambda k: abs(k - service_level))
        return Z_SCORES[closest]

    def get_inventory_status(
        self,
        surge_pct: float = 0.0,
        transit_delay_days: int = 0,
        service_level: float = 0.95,
    ) -> Dict[str, Any]:
        catalog = get_all_skus()
        z_score = self._z_for_service_level(service_level)
        surge_mult = 1.0 + (float(surge_pct) / 100.0)

        skus_out: List[Dict[str, Any]] = []
        total_working_capital_usd = 0.0
        total_order_value_usd = 0.0
        total_sales_at_risk_usd = 0.0
        total_containers_needed = 0
        total_next_30d_units = 0
        accuracies: List[float] = []

        for item in catalog:
            sku = item["sku"]
            df = get_sku_history_df(sku)
            if df.empty:
                continue

            recent_90 = df["daily_demand"].tail(90).values.astype(float)
            base_daily = float(np.mean(recent_90))
            demand_std = float(np.std(recent_90))

            # Adjusted demand under active stress scenario
            adj_daily = base_daily * surge_mult
            adj_std = demand_std * surge_mult

            base_lt = int(item["lead_time_days"])
            eff_lt = max(1, base_lt + int(transit_delay_days))

            # Industrial Safety Stock: Z * sigma_d * sqrt(L)
            safety_stock = int(round(z_score * adj_std * math.sqrt(eff_lt)))
            lead_time_demand = int(round(adj_daily * eff_lt))
            reorder_point = lead_time_demand + safety_stock

            on_hand = int(item["on_hand_units"])
            days_of_supply = round(on_hand / max(adj_daily, 0.1), 1)

            # EOQ: sqrt((2 * annual_demand * order_cost) / holding_cost)
            annual_demand = adj_daily * 365.0
            ordering_cost_usd = 650.0  # Ocean booking + customs doc filing fee
            holding_cost_per_unit = float(item["unit_cost_usd"]) * 0.22
            eoq_units = int(
                round(math.sqrt((2.0 * annual_demand * ordering_cost_usd) / max(holding_cost_per_unit, 0.1)))
            )

            shortfall_units = max(0, reorder_point - on_hand)
            cartons_per_box = int(item["cartons_per_container"])
            if shortfall_units > 0:
                target_order_units = max(shortfall_units, min(eoq_units, int(adj_daily * 30)))
                containers_needed = max(1, math.ceil(target_order_units / cartons_per_box))
                order_units = containers_needed * cartons_per_box
            else:
                containers_needed = 0
                order_units = 0

            unit_cost = float(item["unit_cost_usd"])
            unit_price = float(item["unit_price_usd"])
            working_capital_tied = round(on_hand * unit_cost, 2)
            order_value_usd = round(order_units * unit_cost, 2)

            # Sales at risk if current stock runs out before effective lead time expires
            stockout_days = max(0.0, eff_lt - days_of_supply)
            sales_at_risk = round(stockout_days * adj_daily * unit_price, 2)

            if days_of_supply < eff_lt:
                status = "Critical"
            elif on_hand < reorder_point:
                status = "Watch"
            else:
                status = "Healthy"

            # Pull trained model accuracy cleanly
            forecaster = DemandForecaster(sku).load_or_train()
            model_acc = float(forecaster.metrics.get("accuracy_pct", 90.0))
            model_mape = float(forecaster.metrics.get("mape", 10.0))
            accuracies.append(model_acc)

            # Last 14 days sparkline for UI cards
            sparkline = [round(float(v), 1) for v in df["daily_demand"].tail(14).values]

            total_working_capital_usd += working_capital_tied
            total_order_value_usd += order_value_usd
            total_sales_at_risk_usd += sales_at_risk
            total_containers_needed += containers_needed
            total_next_30d_units += int(round(adj_daily * 30))

            skus_out.append(
                {
                    "sku": sku,
                    "sku_name": item["sku_name"],
                    "category": item["category"],
                    "origin_port": item["origin_port"],
                    "source_store_id": item["source_store_id"],
                    "on_hand_units": on_hand,
                    "avg_daily_demand": round(adj_daily, 1),
                    "demand_std": round(adj_std, 1),
                    "base_lead_time_days": base_lt,
                    "effective_lead_time_days": eff_lt,
                    "safety_stock": safety_stock,
                    "reorder_point": reorder_point,
                    "eoq_units": eoq_units,
                    "days_of_supply": days_of_supply,
                    "recommended_order_units": order_units,
                    "recommended_containers": containers_needed,
                    "cartons_per_container": cartons_per_box,
                    "unit_cost_usd": unit_cost,
                    "unit_price_usd": unit_price,
                    "working_capital_tied_usd": working_capital_tied,
                    "order_value_usd": order_value_usd,
                    "sales_at_risk_usd": sales_at_risk,
                    "model_accuracy_pct": model_acc,
                    "model_mape": model_mape,
                    "status": status,
                    "sparkline_14d": sparkline,
                }
            )

        critical_count = sum(1 for s in skus_out if s["status"] == "Critical")
        watch_count = sum(1 for s in skus_out if s["status"] == "Watch")
        healthy_count = sum(1 for s in skus_out if s["status"] == "Healthy")
        avg_accuracy = round(float(np.mean(accuracies)), 1) if accuracies else 0.0
        in_stock_rate = round(((len(skus_out) - critical_count) / max(len(skus_out), 1)) * 100.0, 1)

        return {
            "scenario": {
                "surge_pct": float(surge_pct),
                "transit_delay_days": int(transit_delay_days),
                "service_level": float(service_level),
                "z_score": z_score,
            },
            "summary": {
                "total_skus": len(skus_out),
                "critical_skus": critical_count,
                "watch_skus": watch_count,
                "healthy_skus": healthy_count,
                "avg_forecast_accuracy_pct": avg_accuracy,
                "in_stock_rate_pct": in_stock_rate,
                "next_30d_units_needed": total_next_30d_units,
                "total_containers_to_order": total_containers_needed,
                "total_working_capital_usd": round(total_working_capital_usd, 2),
                "total_order_value_usd": round(total_order_value_usd, 2),
                "total_sales_at_risk_usd": round(total_sales_at_risk_usd, 2),
            },
            "skus": skus_out,
        }

    def get_overview_payload(self) -> Dict[str, Any]:
        inv = self.get_inventory_status(surge_pct=0.0, transit_delay_days=0, service_level=0.95)
        monthly_hist = get_monthly_demand_totals(months=9)
        metadata = get_metadata()

        # Project next 4 monthly totals from live ML models across all SKUs
        monthly_forecast_totals = [0.0, 0.0, 0.0, 0.0]
        for s in inv["skus"]:
            fc = DemandForecaster(s["sku"]).predict_future(horizon_days=120, demand_surge_pct=0.0)
            pts = fc["forecast"]
            for m_idx in range(4):
                chunk = pts[m_idx * 30 : (m_idx + 1) * 30]
                monthly_forecast_totals[m_idx] += sum(p["predicted_demand"] for p in chunk)

        last_ym = monthly_hist[-1]["ym"] if monthly_hist else "2015-07"
        yr, mo = [int(x) for x in last_ym.split("-")]
        forecast_months = []
        for idx, total_u in enumerate(monthly_forecast_totals, start=1):
            m_next = mo + idx
            y_next = yr + (m_next - 1) // 12
            m_norm = ((m_next - 1) % 12) + 1
            forecast_months.append(
                {
                    "ym": f"{y_next:04d}-{m_norm:02d}",
                    "total_units": int(round(total_u)),
                    "is_forecast": True,
                }
            )

        outlook_series = [
            {"ym": r["ym"], "total_units": int(r["total_units"]), "is_forecast": False}
            for r in monthly_hist
        ] + forecast_months

        # Build prioritized actionable decision alerts
        alerts = []
        for s in sorted(inv["skus"], key=lambda x: x["days_of_supply"]):
            if s["status"] == "Critical":
                alerts.append(
                    {
                        "id": f"ALERT-{s['sku']}",
                        "sku": s["sku"],
                        "severity": "urgent",
                        "title": f"{s['sku_name']} falls below {s['effective_lead_time_days']}d transit coverage ({s['days_of_supply']}d left)",
                        "subtitle": f"${s['sales_at_risk_usd']:,.0f} sales at risk • Recommend ordering {s['recommended_containers']} containers ({s['recommended_order_units']:,} units)",
                        "action_view": "inventory",
                    }
                )
            elif s["status"] == "Watch":
                alerts.append(
                    {
                        "id": f"ALERT-{s['sku']}",
                        "sku": s["sku"],
                        "severity": "warning",
                        "title": f"{s['sku_name']} crossed Reorder Point ({s['on_hand_units']:,} / {s['reorder_point']:,} ROP)",
                        "subtitle": f"Safety stock buffer: {s['safety_stock']:,} units • Origin: {s['origin_port']}",
                        "action_view": "inventory",
                    }
                )
        if not alerts:
            alerts.append(
                {
                    "id": "ALERT-OK",
                    "sku": inv["skus"][0]["sku"] if inv["skus"] else "",
                    "severity": "info",
                    "title": "All monitored SKUs are operating within optimal buffer thresholds",
                    "subtitle": "Run a stress test in S&OP Planner to simulate maritime delays or seasonal spikes.",
                    "action_view": "inventory",
                }
            )

        return {
            "metadata": metadata,
            "summary": inv["summary"],
            "skus": inv["skus"],
            "demand_outlook": outlook_series,
            "alerts": alerts,
        }

    def generate_sap_bapi_payload(
        self,
        surge_pct: float = 0.0,
        transit_delay_days: int = 0,
        service_level: float = 0.95,
    ) -> Dict[str, Any]:
        inv = self.get_inventory_status(
            surge_pct=surge_pct,
            transit_delay_days=transit_delay_days,
            service_level=service_level,
        )
        items_to_order = [s for s in inv["skus"] if s["recommended_containers"] > 0]
        now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

        return {
            "BAPI_NAME": "BAPI_PO_CREATE1",
            "GENERATED_AT_UTC": now_iso,
            "SCENARIO_PARAMETERS": inv["scenario"],
            "PO_HEADER": {
                "COMP_CODE": "OC01",
                "DOC_TYPE": "NB",
                "PURCH_ORG": "OC10",
                "PUR_GROUP": "101",
                "CURRENCY": "USD",
                "CREATED_BY": "OMNICHAIN_AI_SOP_ENGINE",
                "TOTAL_ORDER_VALUE_USD": inv["summary"]["total_order_value_usd"],
            },
            "PO_ITEMS": [
                {
                    "PO_ITEM": f"{idx * 10:05d}",
                    "MATERIAL_ID": s["sku"],
                    "SHORT_TEXT": s["sku_name"],
                    "ORIGIN_PORT": s["origin_port"],
                    "ORDER_QUANTITY_UNITS": s["recommended_order_units"],
                    "CONTAINER_COUNT": s["recommended_containers"],
                    "UNIT_COST_USD": s["unit_cost_usd"],
                    "NET_VALUE_USD": s["order_value_usd"],
                    "SAFETY_STOCK_UNITS": s["safety_stock"],
                    "REORDER_POINT_UNITS": s["reorder_point"],
                    "EFFECTIVE_LEAD_TIME_DAYS": s["effective_lead_time_days"],
                    "MODEL_ACCURACY_PCT": s["model_accuracy_pct"],
                }
                for idx, s in enumerate(items_to_order, start=1)
            ],
            "REPLENISHMENT_LINES_COUNT": len(items_to_order),
        }

    def generate_replenishment_csv(
        self,
        surge_pct: float = 0.0,
        transit_delay_days: int = 0,
        service_level: float = 0.95,
    ) -> str:
        inv = self.get_inventory_status(surge_pct, transit_delay_days, service_level)
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(
            [
                "SKU",
                "SKU Name",
                "Category",
                "Origin Port",
                "Status",
                "On-Hand Units",
                "Avg Daily Demand",
                "Lead Time (Days)",
                "Safety Stock",
                "Reorder Point (ROP)",
                "Days of Supply",
                "Order Units",
                "Containers",
                "Order Value (USD)",
                "Sales At Risk (USD)",
                "ML Accuracy (%)",
            ]
        )
        for s in inv["skus"]:
            writer.writerow(
                [
                    s["sku"],
                    s["sku_name"],
                    s["category"],
                    s["origin_port"],
                    s["status"],
                    s["on_hand_units"],
                    s["avg_daily_demand"],
                    s["effective_lead_time_days"],
                    s["safety_stock"],
                    s["reorder_point"],
                    s["days_of_supply"],
                    s["recommended_order_units"],
                    s["recommended_containers"],
                    s["order_value_usd"],
                    s["sales_at_risk_usd"],
                    s["model_accuracy_pct"],
                ]
            )
        return buf.getvalue()

    def optimize_capital_allocation(
        self,
        budget_usd: float = 200000.0,
        surge_pct: float = 0.0,
        transit_delay_days: int = 0,
        service_level: float = 0.95,
    ) -> Dict[str, Any]:
        """
        Constrained Operations Research Working-Capital Allocator.
        Given a hard CFO procurement budget cap, greedily allocates containers
        to SKUs in descending order of Marginal Stockout Revenue Protected per $1 spent.
        """
        inv = self.get_inventory_status(
            surge_pct=surge_pct,
            transit_delay_days=transit_delay_days,
            service_level=service_level,
        )
        budget = max(0.0, float(budget_usd))
        remaining = budget

        # Build marginal container units with ROI score (protected revenue / container cost)
        candidates = []
        sku_map = {}
        for s in inv["skus"]:
            box_cost = round(s["cartons_per_container"] * s["unit_cost_usd"], 2)
            box_rev = round(s["cartons_per_container"] * s["unit_price_usd"], 2)
            needed = int(s["recommended_containers"])
            sku_map[s["sku"]] = {
                "sku": s["sku"],
                "sku_name": s["sku_name"],
                "category": s["category"],
                "status": s["status"],
                "containers_needed": needed,
                "containers_funded": 0,
                "container_cost_usd": box_cost,
                "allocated_usd": 0.0,
                "revenue_protected_usd": 0.0,
                "unfunded_containers": needed,
            }
            if needed > 0 and box_cost > 0:
                urgency_weight = 2.0 if s["status"] == "Critical" else 1.25
                margin_ratio = (box_rev / box_cost) * urgency_weight
                for box_idx in range(needed):
                    # Slightly diminishing marginal protection per additional container
                    marginal_rev = min(
                        box_rev,
                        max(box_rev * 0.55, s["sales_at_risk_usd"] / max(needed, 1)) if s["sales_at_risk_usd"] > 0 else box_rev * 0.75,
                    )
                    score = (marginal_rev / box_cost) * (urgency_weight - box_idx * 0.04)
                    candidates.append(
                        {
                            "sku": s["sku"],
                            "cost": box_cost,
                            "marginal_rev": round(marginal_rev, 2),
                            "score": score,
                        }
                    )

        candidates.sort(key=lambda x: x["score"], reverse=True)
        for c in candidates:
            if remaining >= c["cost"]:
                remaining -= c["cost"]
                entry = sku_map[c["sku"]]
                entry["containers_funded"] += 1
                entry["unfunded_containers"] = max(0, entry["containers_needed"] - entry["containers_funded"])
                entry["allocated_usd"] = round(entry["allocated_usd"] + c["cost"], 2)
                entry["revenue_protected_usd"] = round(entry["revenue_protected_usd"] + c["marginal_rev"], 2)

        allocations = sorted(
            sku_map.values(),
            key=lambda x: (x["containers_funded"], x["containers_needed"]),
            reverse=True,
        )
        spent = round(budget - remaining, 2)
        total_rev_protected = round(sum(a["revenue_protected_usd"] for a in allocations), 2)
        total_funded = sum(a["containers_funded"] for a in allocations)
        total_needed = sum(a["containers_needed"] for a in allocations)

        return {
            "summary": {
                "budget_usd": round(budget, 2),
                "budget_spent_usd": spent,
                "budget_remaining_usd": round(remaining, 2),
                "budget_utilization_pct": round((spent / max(budget, 1.0)) * 100.0, 1),
                "containers_needed": total_needed,
                "containers_funded": total_funded,
                "coverage_pct": round((total_funded / max(total_needed, 1)) * 100.0, 1) if total_needed else 100.0,
                "revenue_protected_usd": total_rev_protected,
                "capital_roi_x": round(total_rev_protected / max(spent, 1.0), 2) if spent > 0 else 0.0,
            },
            "allocations": allocations,
        }
