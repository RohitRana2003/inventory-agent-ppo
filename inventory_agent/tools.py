"""Tools for the Pharmaceutical Inventory Agent.

Implements the bronze → silver → gold transformations from pharma_ontology.json:

  BRONZE (pharma_ontology.json)  SILVER (computed by tools)       GOLD (agent report)
  ─────────────────────────────  ────────────────────────────     ──────────────────────
  drug_master             →     drug_inventory_enriched     →    inventory_action_report
  inventory_snapshot      →     demand_features             →    wastage_kpi
  demand_history          →     rl_state_vectors
  purchase_orders         →     procurement_performance
  rl_agent_decisions      ↗

Each tool maps to a specific ontology transformation:
  get_inventory_status   → SILVER: drug_inventory_enriched (join drug_master + inventory_snapshot)
  flag_expiry_alerts     → SILVER: risk_level DERIVED transformation
  calculate_wastage_risk → SILVER: demand_features AGGREGATION + wastage projection
  rl_order_decision      → SILVER: rl_state_vectors + GOLD: inventory_action_report
"""
from __future__ import annotations

import json
import math
import statistics
from datetime import datetime
from typing import Optional

from langchain_core.tools import tool

from pathlib import Path

ONTOLOGY_PATH = Path(__file__).parent / "pharma_ontology.json"

with open(ONTOLOGY_PATH, "r", encoding="utf-8") as f:
    _ONTOLOGY = json.load(f)

NOW = datetime.now()

def get_drug_master(drug_id: str | None = None) -> list[dict]:
    data = _ONTOLOGY.get("data", {}).get("pharma_bronze.drug_master", [])
    if drug_id:
        return [d for d in data if d["drug_id"].upper() == drug_id.upper()]
    return list(data)

def get_inventory_snapshot(drug_id: str | None = None) -> list[dict]:
    data = _ONTOLOGY.get("data", {}).get("pharma_bronze.inventory_snapshot", [])
    if drug_id:
        return [d for d in data if d["drug_id"].upper() == drug_id.upper()]
    return list(data)

def get_demand_history(drug_id: str | None = None) -> list[dict]:
    data = _ONTOLOGY.get("data", {}).get("pharma_bronze.demand_history", [])
    if drug_id:
        return [d for d in data if d["drug_id"].upper() == drug_id.upper()]
    return list(data)

def get_purchase_orders(drug_id: str | None = None) -> list[dict]:
    data = _ONTOLOGY.get("data", {}).get("pharma_bronze.purchase_orders", [])
    if drug_id:
        return [d for d in data if d["drug_id"].upper() == drug_id.upper()]
    return list(data)

def log_rl_decision(decision: dict) -> None:
    decisions = _ONTOLOGY.setdefault("data", {}).setdefault("pharma_bronze.rl_agent_decisions", [])
    decisions.append(decision)
    with open(ONTOLOGY_PATH, "w", encoding="utf-8") as file:
        json.dump(_ONTOLOGY, file, indent=2)


# Z-score for 95% service level (Newsvendor model)
Z_95 = 1.645


# ═══════════════════════════════════════════════════════════════════════════
# PPO Model Loader + Inference
# ═══════════════════════════════════════════════════════════════════════════

_ACTION_NAMES = ["URGENT_ORDER", "STANDARD_ORDER", "HOLD", "REDUCE_ORDER", "DO_NOT_ORDER"]
_PPO_MODEL = None  # lazy-loaded on first call
_PPO_AVAILABLE = None  # None = not checked yet

PPO_MODEL_PATH = Path(__file__).parent / "rl" / "ppo_pharma_policy"


def _load_ppo_model():
    """Lazy-load the trained PPO model. Returns the model or None if unavailable."""
    global _PPO_MODEL, _PPO_AVAILABLE

    if _PPO_AVAILABLE is False:
        return None
    if _PPO_MODEL is not None:
        return _PPO_MODEL

    try:
        from stable_baselines3 import PPO as SB3_PPO
        model_file = str(PPO_MODEL_PATH)
        if not Path(model_file + ".zip").exists():
            print(f"  [RL] PPO model not found at {model_file}.zip — using heuristic fallback")
            _PPO_AVAILABLE = False
            return None
        _PPO_MODEL = SB3_PPO.load(model_file)
        _PPO_AVAILABLE = True
        print(f"  [RL] Loaded trained PPO model from {model_file}.zip")
        return _PPO_MODEL
    except ImportError:
        print("  [RL] stable-baselines3 not installed — using heuristic fallback")
        _PPO_AVAILABLE = False
        return None
    except Exception as exc:
        print(f"  [RL] Failed to load PPO model: {exc} — using heuristic fallback")
        _PPO_AVAILABLE = False
        return None


def _ppo_predict(
    state_array: list[float],
    enriched: dict,
    avg_demand: float,
    std_demand: float,
    days_to_expiry: int,
    lead_time: int,
    stock: float,
    max_stock: float,
    safety_stock: float,
) -> tuple[str, str]:
    """Run PPO inference or fall back to heuristic.

    Returns:
        (action_name, rationale_string)
    """
    import numpy as np

    model = _load_ppo_model()

    if model is not None:
        # ── PPO Neural Network Inference ──────────────────────────────
        obs = np.array(state_array, dtype=np.float32)
        action_idx, _ = model.predict(obs, deterministic=True)
        action_idx = int(action_idx)
        action = _ACTION_NAMES[action_idx]

        # Build rationale explaining the PPO decision
        stock_ratio = state_array[0]
        expiry_ratio = state_array[1]
        demand_cv = state_array[2]

        rationale = (
            f"PPO neural network decision based on state "
            f"[stock={stock_ratio:.1%}, expiry={days_to_expiry}d, "
            f"volatility={demand_cv:.1%}]. "
        )

        if action == "URGENT_ORDER":
            rationale += (
                f"Stock critically low. Ordering urgently with 2x safety stock buffer."
            )
        elif action == "STANDARD_ORDER":
            rationale += (
                f"Stock below optimal level. Standard order with safety stock "
                f"({safety_stock:.0f} units)."
            )
        elif action == "HOLD":
            rationale += (
                f"Stock adequate for current demand. No order needed."
            )
        elif action == "REDUCE_ORDER":
            rationale += (
                f"Moderate stock but nearing expiry. Ordering minimal quantity."
            )
        elif action == "DO_NOT_ORDER":
            rationale += (
                f"Ordering would increase wastage risk. Hold current position."
            )

        return action, rationale

    else:
        # ── Heuristic Fallback (no trained model available) ───────────
        usable_horizon = days_to_expiry - lead_time

        if usable_horizon <= 0:
            return "DO_NOT_ORDER", (
                f"Expires in {days_to_expiry}d but lead time is {lead_time}d. "
                f"New stock would arrive after expiry."
            )
        elif stock > avg_demand * days_to_expiry:
            excess = stock - (avg_demand * days_to_expiry)
            return "DO_NOT_ORDER", (
                f"Stock ({stock}) exceeds demand before expiry "
                f"({avg_demand * days_to_expiry:.0f} units). ~{excess:.0f} will waste."
            )
        elif stock < enriched["reorder_point"] and usable_horizon > lead_time:
            if stock < safety_stock:
                return "URGENT_ORDER", (
                    f"Stock ({stock}) below safety stock ({safety_stock:.0f}). "
                    f"Stockout risk during lead time."
                )
            else:
                return "STANDARD_ORDER", (
                    f"Stock ({stock}) below reorder point ({enriched['reorder_point']}). "
                    f"Horizon {usable_horizon}d."
                )
        elif (stock / max_stock) > 0.7 and days_to_expiry < 30:
            return "REDUCE_ORDER", (
                f"High stock ({stock / max_stock:.0%}) near expiry ({days_to_expiry}d)."
            )
        else:
            return "HOLD", (
                f"Stock covers {enriched['days_of_supply']:.0f} days. "
                f"Shelf life {days_to_expiry}d. No action needed."
            )

# ═══════════════════════════════════════════════════════════════════════════
# SILVER TRANSFORMATION: drug_inventory_enriched
# Table mapping: drug_master + inventory_snapshot → drug_inventory_enriched
# Column mappings: DIRECT (drug_id, name, category, current_stock)
#                  DERIVED (stock_ratio, days_to_expiry, days_of_supply, risk_level)
# ═══════════════════════════════════════════════════════════════════════════

def _build_enriched_inventory(drug_id: str | None = None) -> list[dict]:
    """Apply the drug_inventory_enriched silver transformation.

    Joins drug_master with inventory_snapshot and computes derived columns
    exactly as defined in pharma_ontology.json column_mappings.
    """
    drugs = get_drug_master(drug_id)
    results = []

    for drug in drugs:
        snapshots = get_inventory_snapshot(drug["drug_id"])
        if not snapshots:
            continue
        snap = snapshots[0]  # latest snapshot

        # DERIVED: days_to_expiry = datediff(expiry_date, current_date)
        expiry = datetime.strptime(snap["expiry_date"], "%Y-%m-%d")
        days_to_expiry = (expiry - NOW).days

        # DERIVED: stock_ratio = current_stock / max_stock
        stock_ratio = snap["current_stock"] / drug["max_stock"]

        # Compute demand avg from demand_history (needed for days_of_supply)
        demand_rows = get_demand_history(drug["drug_id"])
        demand_avg = 0.0
        demand_std = 0.0
        if demand_rows:
            quantities = [d["quantity_dispensed"] for d in demand_rows]
            demand_avg = statistics.mean(quantities)
            demand_std = statistics.stdev(quantities) if len(quantities) > 1 else 0.0

        # DERIVED: days_of_supply = current_stock / daily_demand_avg
        days_of_supply = snap["current_stock"] / demand_avg if demand_avg > 0 else float("inf")

        # DERIVED: risk_level classification
        if days_to_expiry <= 10:
            risk_level = "CRITICAL"
        elif days_to_expiry <= 30 or snap["current_stock"] < drug["reorder_point"]:
            risk_level = "WARNING"
        else:
            risk_level = "NORMAL"

        results.append({
            # DIRECT columns from drug_master
            "drug_id": drug["drug_id"],
            "name": drug["name"],
            "category": drug["category"],
            "unit": drug["unit"],
            "reorder_point": drug["reorder_point"],
            "max_stock": drug["max_stock"],
            "unit_cost": drug["unit_cost"],
            "wastage_penalty_per_unit": drug["wastage_penalty_per_unit"],
            "shortage_penalty_per_unit": drug["shortage_penalty_per_unit"],
            "lead_time_days": drug["lead_time_days"],
            "storage": drug["storage"],
            "supplier": drug["supplier"],
            # DIRECT columns from inventory_snapshot
            "batch_id": snap["batch_id"],
            "current_stock": snap["current_stock"],
            "expiry_date": snap["expiry_date"],
            "warehouse_id": snap["warehouse_id"],
            # DERIVED columns (silver transformations)
            "stock_ratio": round(stock_ratio, 3),
            "days_to_expiry": days_to_expiry,
            "days_of_supply": round(days_of_supply, 1),
            "risk_level": risk_level,
            # Demand stats (used by downstream tools)
            "daily_demand_avg": round(demand_avg, 2),
            "daily_demand_std": round(demand_std, 2),
        })

    return results


# ═══════════════════════════════════════════════════════════════════════════
# SILVER TRANSFORMATION: demand_features
# Table mapping: demand_history → demand_features
# Column mappings: AGGREGATION (demand_avg_30d, demand_std_30d)
#                  DERIVED     (cv_30d, trend_indicator)
# ═══════════════════════════════════════════════════════════════════════════

def _build_demand_features(drug_id: str) -> dict:
    """Apply the demand_features silver transformation.

    Computes rolling 30d avg/std using the demand_history bronze table,
    exactly as described in the ontology's AGGREGATION column_mappings
    (Window.partitionBy("drug_id").orderBy("demand_date").rowsBetween(-29, 0)).
    """
    rows = get_demand_history(drug_id)
    if not rows:
        return {"drug_id": drug_id, "demand_avg_30d": 0, "demand_std_30d": 0,
                "cv_30d": 0, "trend_indicator": "STABLE"}

    quantities = [r["quantity_dispensed"] for r in rows]

    # AGGREGATION: rolling 30d avg and std
    demand_avg_30d = statistics.mean(quantities)
    demand_std_30d = statistics.stdev(quantities) if len(quantities) > 1 else 0.0

    # DERIVED: cv_30d = demand_std_30d / demand_avg_30d
    cv_30d = demand_std_30d / demand_avg_30d if demand_avg_30d > 0 else 0.0

    # DERIVED: trend_indicator (7d vs 30d comparison)
    recent_7d = quantities[-7:] if len(quantities) >= 7 else quantities
    avg_7d = statistics.mean(recent_7d)
    if avg_7d > demand_avg_30d * 1.1:
        trend = "INCREASING"
    elif avg_7d < demand_avg_30d * 0.9:
        trend = "DECREASING"
    else:
        trend = "STABLE"

    return {
        "drug_id": drug_id,
        "demand_avg_30d": round(demand_avg_30d, 2),
        "demand_std_30d": round(demand_std_30d, 2),
        "cv_30d": round(cv_30d, 3),
        "trend_indicator": trend,
    }


# ═══════════════════════════════════════════════════════════════════════════
# Tool 1: get_inventory_status (orchestrator tool)
# Implements: drug_inventory_enriched silver transformation
# ═══════════════════════════════════════════════════════════════════════════

@tool
def get_inventory_status(drug_id: Optional[str] = None) -> str:
    """Get current inventory status by joining drug_master + inventory_snapshot.

    This implements the pharma_silver.drug_inventory_enriched transformation
    from the pharma ontology — joining bronze tables and computing derived
    columns (stock_ratio, days_to_expiry, days_of_supply, risk_level).

    Args:
        drug_id: Optional drug ID (e.g. 'D001'). If omitted, returns all drugs.

    Returns:
        JSON string with enriched inventory data.
    """
    enriched = _build_enriched_inventory(drug_id)

    if drug_id and not enriched:
        return json.dumps({"error": f"Drug '{drug_id}' not found. Valid IDs: D001-D005"})

    if drug_id:
        return json.dumps(enriched[0], indent=2)

    # Summary view for all drugs
    summary = []
    for e in enriched:
        summary.append({
            "drug_id": e["drug_id"],
            "name": e["name"],
            "stock": e["current_stock"],
            "max_stock": e["max_stock"],
            "stock_ratio": e["stock_ratio"],
            "days_to_expiry": e["days_to_expiry"],
            "days_of_supply": e["days_of_supply"],
            "daily_demand": e["daily_demand_avg"],
            "risk_level": e["risk_level"],
            "batch_id": e["batch_id"],
        })
    return json.dumps(summary, indent=2)


# ═══════════════════════════════════════════════════════════════════════════
# Tool 2: flag_expiry_alerts (inventory_analyst subagent)
# Implements: risk_level DERIVED transformation + wastage projection
# ═══════════════════════════════════════════════════════════════════════════

@tool
def flag_expiry_alerts(days_threshold: int = 14) -> str:
    """Scan enriched inventory and flag drugs expiring within N days.

    Uses the drug_inventory_enriched silver table to identify at-risk drugs,
    applying the risk_level DERIVED transformation from the pharma ontology.

    Args:
        days_threshold: Days to look ahead for expiry. Default 14.

    Returns:
        JSON array of drugs at risk with projected wastage.
    """
    enriched = _build_enriched_inventory()
    alerts = []

    for e in enriched:
        if e["days_to_expiry"] <= days_threshold:
            # Project wastage using demand features
            projected_demand = e["daily_demand_avg"] * e["days_to_expiry"]
            projected_wastage = max(0, e["current_stock"] - projected_demand)
            wastage_cost = projected_wastage * e["wastage_penalty_per_unit"]

            risk_level = "CRITICAL" if e["days_to_expiry"] <= 7 else (
                "HIGH" if e["days_to_expiry"] <= 14 else "MODERATE"
            )

            alerts.append({
                "drug_id": e["drug_id"],
                "name": e["name"],
                "batch_id": e["batch_id"],
                "days_to_expiry": e["days_to_expiry"],
                "current_stock": e["current_stock"],
                "projected_demand": round(projected_demand, 1),
                "projected_wastage_units": round(projected_wastage, 1),
                "projected_wastage_cost": round(wastage_cost, 2),
                "risk_level": risk_level,
            })

    if not alerts:
        return json.dumps({"message": f"No drugs expiring within {days_threshold} days."})

    risk_order = {"CRITICAL": 0, "HIGH": 1, "MODERATE": 2}
    alerts.sort(key=lambda x: risk_order.get(x["risk_level"], 3))
    return json.dumps(alerts, indent=2)


# ═══════════════════════════════════════════════════════════════════════════
# Tool 3: calculate_wastage_risk (inventory_analyst subagent)
# Implements: demand_features AGGREGATION + wastage projection
# ═══════════════════════════════════════════════════════════════════════════

@tool
def calculate_wastage_risk(drug_id: str) -> str:
    """Calculate detailed wastage risk using demand_features aggregation.

    Joins drug_inventory_enriched with demand_features (both silver tables)
    to project wastage scenarios using demand statistics from the ontology's
    AGGREGATION transformations (30d rolling avg/std).

    Args:
        drug_id: Drug ID to analyze (e.g. 'D001').

    Returns:
        JSON with detailed risk analysis including confidence intervals.
    """
    enriched = _build_enriched_inventory(drug_id)
    if not enriched:
        return json.dumps({"error": f"Drug '{drug_id}' not found."})
    e = enriched[0]

    # Get demand features (silver transformation)
    features = _build_demand_features(drug_id)

    days = e["days_to_expiry"]
    stock = e["current_stock"]
    avg = features["demand_avg_30d"]
    std = features["demand_std_30d"]

    # Expected consumption
    expected_consumption = avg * days
    high_demand_consumption = (avg + 1.96 * std) * days
    low_demand_consumption = max(0, (avg - 1.96 * std) * days)

    # Wastage scenarios
    expected_wastage = max(0, stock - expected_consumption)
    best_case_wastage = max(0, stock - high_demand_consumption)
    worst_case_wastage = max(0, stock - low_demand_consumption)

    # Shortage
    expected_shortage = max(0, expected_consumption - stock)

    # Financial
    wastage_cost = expected_wastage * e["wastage_penalty_per_unit"]
    shortage_cost = expected_shortage * e["shortage_penalty_per_unit"]

    return json.dumps({
        "drug_id": e["drug_id"],
        "name": e["name"],
        "batch_id": e["batch_id"],
        # From drug_inventory_enriched (silver)
        "current_stock": stock,
        "days_to_expiry": days,
        "stock_ratio": e["stock_ratio"],
        "risk_level": e["risk_level"],
        # From demand_features (silver)
        "demand_avg_30d": features["demand_avg_30d"],
        "demand_std_30d": features["demand_std_30d"],
        "demand_volatility_cv": features["cv_30d"],
        "demand_trend": features["trend_indicator"],
        # Derived projections
        "days_of_supply": e["days_of_supply"],
        "expected_consumption_before_expiry": round(expected_consumption, 1),
        "expected_wastage_units": round(expected_wastage, 1),
        "best_case_wastage": round(best_case_wastage, 1),
        "worst_case_wastage": round(worst_case_wastage, 1),
        "expected_shortage_units": round(expected_shortage, 1),
        "wastage_cost": round(wastage_cost, 2),
        "shortage_cost": round(shortage_cost, 2),
        "net_financial_risk": round(wastage_cost + shortage_cost, 2),
    }, indent=2)


# ═══════════════════════════════════════════════════════════════════════════
# Tool 4: rl_order_decision (rl_optimizer subagent)
# Implements: rl_state_vectors (silver) + inventory_action_report (gold)
#
# 1. Builds RL state vector from enriched inventory + demand features
# 2. Applies PPO-style policy (Newsvendor + safety stock)
# 3. Logs decision to rl_agent_decisions bronze table
# 4. Returns gold-layer action report row
# ═══════════════════════════════════════════════════════════════════════════

@tool
def rl_order_decision(drug_id: str) -> str:
    """Run RL ordering policy for a drug — full bronze→silver→gold pipeline.

    Pipeline:
      1. SILVER: Build rl_state_vector from drug_inventory_enriched + demand_features
         State = [stock_ratio, expiry_ratio, demand_volatility]
      2. POLICY: Apply PPO-style Newsvendor policy with safety stock (z=1.645)
         Action ∈ {URGENT_ORDER, STANDARD_ORDER, HOLD, REDUCE_ORDER, DO_NOT_ORDER}
         Reward = -(W × wastage + S × shortage + C × qty)
      3. BRONZE: Log decision to rl_agent_decisions table
      4. GOLD: Return inventory_action_report row

    Args:
        drug_id: Drug ID (e.g. 'D001').

    Returns:
        JSON with RL state, action, quantity, reward, and rationale.
    """
    # ── Step 1: Build silver tables ──────────────────────────────────────
    enriched = _build_enriched_inventory(drug_id)
    if not enriched:
        return json.dumps({"error": f"Drug '{drug_id}' not found."})
    e = enriched[0]
    features = _build_demand_features(drug_id)

    stock = e["current_stock"]
    max_stock = e["max_stock"]
    days_to_expiry = e["days_to_expiry"]
    lead_time = e["lead_time_days"]
    avg_demand = features["demand_avg_30d"]
    std_demand = features["demand_std_30d"]
    unit_cost = e["unit_cost"]
    W = e["wastage_penalty_per_unit"]
    S = e["shortage_penalty_per_unit"]

    # ── RL State Vector (pharma_silver.rl_state_vectors) ────────────────
    stock_ratio = stock / max_stock
    expiry_ratio = min(days_to_expiry / 365, 1.0)
    demand_volatility = features["cv_30d"]

    state_vector = {
        "stock_ratio": round(stock_ratio, 3),
        "expiry_ratio": round(expiry_ratio, 3),
        "demand_volatility": round(demand_volatility, 3),
    }
    state_array = [stock_ratio, expiry_ratio, demand_volatility,
                   lead_time / 14.0, 0.5]  # last: days_since_order/30 (simulated)

    # ── Usable horizon ──────────────────────────────────────────────────
    usable_horizon = days_to_expiry - lead_time

    # ── Safety stock (Newsvendor at 95% service level) ──────────────────
    safety_stock = Z_95 * std_demand * math.sqrt(lead_time) if std_demand > 0 else 0

    # ── PPO Policy Decision ─────────────────────────────────────────────
    # Load trained neural network (lazy load on first call)
    ppo_action, ppo_rationale = _ppo_predict(state_array, e, avg_demand, std_demand,
                                              days_to_expiry, lead_time, stock,
                                              max_stock, safety_stock)
    action = ppo_action

    # Compute order quantity based on PPO action
    usable_horizon = days_to_expiry - lead_time
    if action == "URGENT_ORDER":
        order_qty = max(0, round(avg_demand * lead_time + 2 * safety_stock - stock))
        order_qty = min(order_qty, max_stock - stock)
    elif action == "STANDARD_ORDER":
        target = avg_demand * min(usable_horizon, 30) + safety_stock
        order_qty = max(0, round(target - stock))
        order_qty = min(order_qty, max_stock - stock)
    elif action == "REDUCE_ORDER":
        order_qty = max(0, round(avg_demand * lead_time * 0.5))
        order_qty = min(order_qty, max_stock - stock)
    else:  # HOLD or DO_NOT_ORDER
        order_qty = 0

    rationale = ppo_rationale

    # ── Reward estimate ─────────────────────────────────────────────────
    projected_wastage = max(0, (stock + order_qty) - avg_demand * days_to_expiry)
    projected_shortage = max(0, avg_demand * lead_time - stock)
    reward = -(W * projected_wastage + S * projected_shortage + unit_cost * order_qty)

    # ── Priority (gold transformation) ──────────────────────────────────
    if e["risk_level"] == "CRITICAL":
        priority = "P1"
    elif e["risk_level"] == "WARNING" or action == "URGENT_ORDER":
        priority = "P2"
    elif action in ("STANDARD_ORDER", "REDUCE_ORDER"):
        priority = "P3"
    else:
        priority = "P4"

    # ── Step 3: Log to rl_agent_decisions bronze table ──────────────────
    log_rl_decision({
        "decision_id": f"RLD-{drug_id}-{NOW.strftime('%Y%m%d%H%M')}",
        "drug_id": drug_id,
        "decision_timestamp": NOW.isoformat(),
        "state_vector": [round(v, 3) for v in state_array],
        "action": action,
        "order_qty": order_qty,
        "reward": round(reward, 2),
        "rationale": rationale,
    })

    # ── Step 4: Return gold-layer action report row ─────────────────────
    return json.dumps({
        "drug_id": e["drug_id"],
        "name": e["name"],
        "batch_id": e["batch_id"],
        # Silver: rl_state_vectors
        "rl_state": state_vector,
        "state_array": [round(v, 3) for v in state_array],
        # Silver: demand_features
        "demand_avg_30d": features["demand_avg_30d"],
        "demand_trend": features["trend_indicator"],
        # Gold: inventory_action_report
        "rl_action": action,
        "recommended_order_qty": order_qty,
        "safety_stock": round(safety_stock, 1),
        "usable_horizon_days": usable_horizon,
        "priority": priority,
        "policy_rationale": rationale,
        "estimated_reward": round(reward, 2),
        "expected_wastage_units": round(projected_wastage, 1),
        "expected_shortage_units": round(projected_shortage, 1),
        "financial_impact": round(abs(reward), 2),
    }, indent=2)
