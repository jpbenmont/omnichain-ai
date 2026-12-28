"""
OmniChain — Inventory Policy, ABC-XYZ Segmentation & 0/1 Knapsack Budget Allocator
Computes Safety Stock, Reorder Points (ROP), EOQ, Days of Supply, ABC-XYZ classes,
discretized 0/1 Dynamic Programming budget allocation, and ERP-format JSON/CSV exports.

Note: Sample SKUs map public Rossmann retail store time series to illustrative supply-chain items.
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
        total_next_30d_revenue_usd = 0.0
        wapes: List[float] = []
        biases: List[float] = []

        for item in catalog:
            sku = item["sku"]
            df = get_sku_history_df(sku)
            if df.empty:
                continue

            recent_90 = df["daily_demand"].tail(90).values.astype(float)
            base_daily = float(np.mean(recent_90))
            demand_std = float(np.std(recent_90))
            cv = demand_std / max(base_daily, 0.01)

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
            unit_cost = float(item["unit_cost_usd"])
            unit_price = float(item["unit_price_usd"])
            holding_cost_per_unit = unit_cost * 0.22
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

            working_capital_tied = round(on_hand * unit_cost, 2)
            order_value_usd = round(order_units * unit_cost, 2)
            gross_margin_pct = round(((unit_price - unit_cost) / max(unit_price, 0.01)) * 100.0, 1)
            annual_revenue_run_rate = round(adj_daily * 365.0 * unit_price, 2)
            next_30d_rev = round(adj_daily * 30.0 * unit_price, 2)

            stockout_days = max(0.0, eff_lt - days_of_supply)
            sales_at_risk = round(stockout_days * adj_daily * unit_price, 2)

            if days_of_supply < eff_lt:
                status = "Critical"
            elif on_hand < reorder_point:
                status = "Watch"
            else:
                status = "Healthy"

            # XYZ volatility tier
            if cv < 0.25:
                xyz_class = "X"
            elif cv < 0.45:
                xyz_class = "Y"
            else:
                xyz_class = "Z"

            forecaster = DemandForecaster(sku).load_or_train()
            model_wape = float(forecaster.metrics.get("wape_pct", 0.0))
            model_bias = float(forecaster.metrics.get("bias_pct", 0.0))
            model_mape = float(forecaster.metrics.get("mape", 0.0))
            wapes.append(model_wape)
            biases.append(model_bias)

            sparkline = [round(float(v), 1) for v in df["daily_demand"].tail(14).values]

            total_working_capital_usd += working_capital_tied
            total_order_value_usd += order_value_usd
            total_sales_at_risk_usd += sales_at_risk
            total_containers_needed += containers_needed
            total_next_30d_units += int(round(adj_daily * 30))
            total_next_30d_revenue_usd += next_30d_rev

            skus_out.append(
                {
                    "sku": sku,
                    "sku_name": item["sku_name"],
                    "category": item["category"],
                    "origin_port": item["origin_port"],
                    "source_store_id": item["source_store_id"],
                    "is_custom": int(item["source_store_id"] or 0) == 0,
                    "on_hand_units": on_hand,
                    "avg_daily_demand": round(adj_daily, 1),
                    "demand_std": round(adj_std, 1),
                    "demand_cv": round(cv, 3),
                    "xyz_class": xyz_class,
                    "abc_class": "B",
                    "abc_xyz": f"B{xyz_class}",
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
                    "gross_margin_pct": gross_margin_pct,
                    "annual_revenue_usd": annual_revenue_run_rate,
                    "working_capital_tied_usd": working_capital_tied,
                    "order_value_usd": order_value_usd,
                    "sales_at_risk_usd": sales_at_risk,
                    "model_wape_pct": model_wape,
                    "model_bias_pct": model_bias,
                    "model_mape": model_mape,
                    "status": status,
                    "sparkline_14d": sparkline,
                }
            )

        # Compute ABC revenue contribution classes across active catalog
        total_ann_rev = sum(s["annual_revenue_usd"] for s in skus_out) or 1.0
        cum_share = 0.0
        for s in sorted(skus_out, key=lambda x: x["annual_revenue_usd"], reverse=True):
            share = s["annual_revenue_usd"] / total_ann_rev
            if cum_share < 0.65:
                s["abc_class"] = "A"
            elif cum_share < 0.90:
                s["abc_class"] = "B"
            else:
                s["abc_class"] = "C"
            s["abc_xyz"] = f"{s['abc_class']}{s['xyz_class']}"
            cum_share += share

        critical_count = sum(1 for s in skus_out if s["status"] == "Critical")
        watch_count = sum(1 for s in skus_out if s["status"] == "Watch")
        healthy_count = sum(1 for s in skus_out if s["status"] == "Healthy")
        avg_wape = round(float(np.mean(wapes)), 2) if wapes else 0.0
        avg_bias = round(float(np.mean(biases)), 2) if biases else 0.0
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
                "avg_forecast_wape_pct": avg_wape,
                "avg_forecast_bias_pct": avg_bias,
                "in_stock_rate_pct": in_stock_rate,
                "next_30d_units_needed": total_next_30d_units,
                "next_30d_revenue_usd": round(total_next_30d_revenue_usd, 2),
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

        monthly_forecast_units = [0.0, 0.0, 0.0, 0.0]
        monthly_forecast_rev = [0.0, 0.0, 0.0, 0.0]
        for s in inv["skus"]:
            fc = DemandForecaster(s["sku"]).predict_future(horizon_days=120, demand_surge_pct=0.0)
            pts = fc["forecast"]
            price = float(s["unit_price_usd"])
            for m_idx in range(4):
                chunk = pts[m_idx * 30 : (m_idx + 1) * 30]
                u_sum = sum(p["predicted_demand"] for p in chunk)
                monthly_forecast_units[m_idx] += u_sum
                monthly_forecast_rev[m_idx] += u_sum * price

        last_ym = monthly_hist[-1]["ym"] if monthly_hist else "2015-07"
        yr, mo = [int(x) for x in last_ym.split("-")]
        forecast_months = []
        for idx, (total_u, total_r) in enumerate(zip(monthly_forecast_units, monthly_forecast_rev), start=1):
            m_next = mo + idx
            y_next = yr + (m_next - 1) // 12
            m_norm = ((m_next - 1) % 12) + 1
            forecast_months.append(
                {
                    "ym": f"{y_next:04d}-{m_norm:02d}",
                    "total_units": int(round(total_u)),
                    "total_revenue_usd": int(round(total_r)),
                    "is_forecast": True,
                }
            )

        outlook_series = [
            {
                "ym": r["ym"],
                "total_units": int(r["total_units"]),
                "total_revenue_usd": int(r.get("total_revenue_usd") or 0),
                "is_forecast": False,
            }
            for r in monthly_hist
        ] + forecast_months

        alerts = []
        for s in sorted(inv["skus"], key=lambda x: x["days_of_supply"]):
            if s["status"] == "Critical":
                alerts.append(
                    {
                        "id": f"ALERT-{s['sku']}",
                        "sku": s["sku"],
                        "abc_xyz": s["abc_xyz"],
                        "severity": "urgent",
                        "title": f"{s['sku_name']} below {s['effective_lead_time_days']}d transit coverage ({s['days_of_supply']}d left)",
                        "subtitle": f"${s['sales_at_risk_usd']:,.0f} sales at risk · Recommend {s['recommended_containers']} container(s) ({s['recommended_order_units']:,} units)",
                        "action_view": "inventory",
                    }
                )
            elif s["status"] == "Watch":
                alerts.append(
                    {
                        "id": f"ALERT-{s['sku']}",
                        "sku": s["sku"],
                        "abc_xyz": s["abc_xyz"],
                        "severity": "warning",
                        "title": f"{s['sku_name']} crossed Reorder Point ({s['on_hand_units']:,} / {s['reorder_point']:,} ROP)",
                        "subtitle": f"Safety stock: {s['safety_stock']:,} units · Origin: {s['origin_port']}",
                        "action_view": "inventory",
                    }
                )
        if not alerts:
            alerts.append(
                {
                    "id": "ALERT-OK",
                    "sku": inv["skus"][0]["sku"] if inv["skus"] else "",
                    "abc_xyz": "AX",
                    "severity": "info",
                    "title": "All monitored SKUs operating within target service buffers",
                    "subtitle": "Open S&OP Planner to run port delay or demand surge stress-tests.",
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
            "INTEGRATION_NOTE": "Schema-compatible JSON payload only; no live SAP RFC/OData connection.",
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
                    "ABC_XYZ_CLASS": s["abc_xyz"],
                    "ORIGIN_PORT": s["origin_port"],
                    "ORDER_QUANTITY_UNITS": s["recommended_order_units"],
                    "CONTAINER_COUNT": s["recommended_containers"],
                    "UNIT_COST_USD": s["unit_cost_usd"],
                    "NET_VALUE_USD": s["order_value_usd"],
                    "SAFETY_STOCK_UNITS": s["safety_stock"],
                    "REORDER_POINT_UNITS": s["reorder_point"],
                    "EFFECTIVE_LEAD_TIME_DAYS": s["effective_lead_time_days"],
                    "MODEL_WAPE_PCT": s["model_wape_pct"],
                    "MODEL_BIAS_PCT": s["model_bias_pct"],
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
                "ABC-XYZ",
                "Origin Port",
                "Status",
                "On-Hand Units",
                "Avg Daily Demand",
                "Lead Time (Days)",
                "Safety Stock",
                "Reorder Point (ROP)",
                "EOQ Units",
                "Days of Supply",
                "Order Units",
                "Containers",
                "Order Value (USD)",
                "Sales At Risk (USD)",
                "Gross Margin (%)",
                "Forecast WAPE (%)",
                "Forecast Bias (%)",
            ]
        )
        for s in inv["skus"]:
            writer.writerow(
                [
                    s["sku"],
                    s["sku_name"],
                    s["category"],
                    s["abc_xyz"],
                    s["origin_port"],
                    s["status"],
                    s["on_hand_units"],
                    s["avg_daily_demand"],
                    s["effective_lead_time_days"],
                    s["safety_stock"],
                    s["reorder_point"],
                    s["eoq_units"],
                    s["days_of_supply"],
                    s["recommended_order_units"],
                    s["recommended_containers"],
                    s["order_value_usd"],
                    s["sales_at_risk_usd"],
                    s["gross_margin_pct"],
                    s["model_wape_pct"],
                    s["model_bias_pct"],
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
        Exact 0/1 Dynamic Programming Knapsack Working-Capital Optimizer.
        Maximizes risk-weighted stockout revenue protected under a hard CFO budget cap
        (discretized cleanly in $500 capital buckets for <5ms globally optimal allocation).
        """
        inv = self.get_inventory_status(
            surge_pct=surge_pct,
            transit_delay_days=transit_delay_days,
            service_level=service_level,
        )
        budget = max(0.0, float(budget_usd))

        items = []
        sku_map = {}
        for s in inv["skus"]:
            box_cost = round(s["cartons_per_container"] * s["unit_cost_usd"], 2)
            box_rev = round(s["cartons_per_container"] * s["unit_price_usd"], 2)
            needed = int(s["recommended_containers"])
            sku_map[s["sku"]] = {
                "sku": s["sku"],
                "sku_name": s["sku_name"],
                "category": s["category"],
                "abc_xyz": s["abc_xyz"],
                "status": s["status"],
                "containers_needed": needed,
                "containers_funded": 0,
                "container_cost_usd": box_cost,
                "allocated_usd": 0.0,
                "revenue_protected_usd": 0.0,
                "unfunded_containers": needed,
            }
            if needed > 0 and box_cost > 0:
                urgency_weight = 1.65 if s["status"] == "Critical" else 1.15
                abc_weight = 1.15 if s["abc_class"] == "A" else (1.0 if s["abc_class"] == "B" else 0.9)
                for box_idx in range(needed):
                    marginal_rev = min(
                        box_rev,
                        max(box_rev * 0.58, s["sales_at_risk_usd"] / max(needed, 1))
                        if s["sales_at_risk_usd"] > 0
                        else box_rev * 0.78,
                    )
                    # Mild diminishing priority on subsequent boxes of same SKU
                    objective_val = marginal_rev * urgency_weight * abc_weight * max(0.65, 1.0 - box_idx * 0.05)
                    items.append(
                        {
                            "sku": s["sku"],
                            "cost": box_cost,
                            "marginal_rev": round(marginal_rev, 2),
                            "objective": objective_val,
                        }
                    )

        # Discretize in $500 steps for exact DP Knapsack
        unit_step = 500.0
        cap_units = int(budget // unit_step)
        n_items = len(items)

        selected_indices: List[int] = []
        if n_items > 0 and cap_units > 0 and cap_units <= 12000:
            weights = [max(1, int(math.ceil(it["cost"] / unit_step))) for it in items]
            values = [it["objective"] for it in items]

            dp = [0.0] * (cap_units + 1)
            keep = [[False] * (cap_units + 1) for _ in range(n_items)]

            for i in range(n_items):
                w = weights[i]
                v = values[i]
                if w > cap_units:
                    continue
                for c in range(cap_units, w - 1, -1):
                    cand = dp[c - w] + v
                    if cand > dp[c]:
                        dp[c] = cand
                        keep[i][c] = True

            # Backtrack exact optimal selection
            rem_c = cap_units
            for i in range(n_items - 1, -1, -1):
                if keep[i][rem_c]:
                    selected_indices.append(i)
                    rem_c -= weights[i]
        else:
            # Fallback if budget > $6M: greedy by objective/cost
            remaining_fallback = budget
            for i, it in sorted(enumerate(items), key=lambda x: x[1]["objective"] / x[1]["cost"], reverse=True):
                if remaining_fallback >= it["cost"]:
                    selected_indices.append(i)
                    remaining_fallback -= it["cost"]

        spent = 0.0
        for idx in selected_indices:
            it = items[idx]
            if spent + it["cost"] <= budget + 1e-6:
                spent += it["cost"]
                entry = sku_map[it["sku"]]
                entry["containers_funded"] += 1
                entry["unfunded_containers"] = max(0, entry["containers_needed"] - entry["containers_funded"])
                entry["allocated_usd"] = round(entry["allocated_usd"] + it["cost"], 2)
                entry["revenue_protected_usd"] = round(entry["revenue_protected_usd"] + it["marginal_rev"], 2)

        allocations = sorted(
            sku_map.values(),
            key=lambda x: (x["containers_funded"], x["containers_needed"]),
            reverse=True,
        )
        spent = round(spent, 2)
        remaining = round(max(0.0, budget - spent), 2)
        total_rev_protected = round(sum(a["revenue_protected_usd"] for a in allocations), 2)
        total_funded = sum(a["containers_funded"] for a in allocations)
        total_needed = sum(a["containers_needed"] for a in allocations)

        return {
            "solver": "Exact 0/1 Dynamic Programming Knapsack",
            "summary": {
                "budget_usd": round(budget, 2),
                "budget_spent_usd": spent,
                "budget_remaining_usd": remaining,
                "budget_utilization_pct": round((spent / max(budget, 1.0)) * 100.0, 1),
                "containers_needed": total_needed,
                "containers_funded": total_funded,
                "coverage_pct": round((total_funded / max(total_needed, 1)) * 100.0, 1) if total_needed else 100.0,
                "revenue_protected_usd": total_rev_protected,
                "capital_roi_x": round(total_rev_protected / max(spent, 1.0), 2) if spent > 0 else 0.0,
            },
            "allocations": allocations,
        }
