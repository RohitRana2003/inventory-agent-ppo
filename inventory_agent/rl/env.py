"""Gymnasium Environment for Pharmaceutical Inventory Management.

Simulates a single drug's inventory over time. Each step = 1 day.
The RL agent observes the current state and decides an ordering action.

State space (5 continuous values, all normalized 0-1):
    [stock_ratio, expiry_ratio, demand_volatility, lead_time_ratio, pending_order_ratio]

Action space (5 discrete actions):
    0 = URGENT_ORDER      →  order (lead_time_demand + 2 * safety_stock)
    1 = STANDARD_ORDER    →  order (lead_time_demand + safety_stock)
    2 = HOLD              →  order nothing
    3 = REDUCE_ORDER      →  order (lead_time_demand * 0.5)
    4 = DO_NOT_ORDER      →  order nothing (same as HOLD but explicit)

Reward:
    R = -(W * wastage + S * shortage + C * order_qty)

Episode terminates after `episode_length` days (default: 90 days = 1 quarter).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces


# Z-score for 95% service level
Z_95 = 1.645

# Action names (index → name mapping)
ACTION_NAMES = ["URGENT_ORDER", "STANDARD_ORDER", "HOLD", "REDUCE_ORDER", "DO_NOT_ORDER"]


class PharmaInventoryEnv(gym.Env):
    """Gymnasium environment simulating pharmaceutical inventory for one drug.

    The environment loads drug parameters from pharma_ontology.json and
    simulates daily demand, stock depletion, expiry, and order arrivals.

    Args:
        drug_id: Which drug to simulate (e.g., 'D004'). If None, picks randomly.
        episode_length: Number of days per episode (default: 90).
        ontology_path: Path to pharma_ontology.json.
    """

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        drug_id: str | None = None,
        episode_length: int = 90,
        ontology_path: str | Path | None = None,
    ):
        super().__init__()

        # Load ontology data
        if ontology_path is None:
            ontology_path = Path(__file__).parent.parent / "pharma_ontology.json"
        with open(ontology_path, "r", encoding="utf-8") as f:
            ontology = json.load(f)

        data = ontology.get("data", {})
        self._drug_master = data.get("pharma_bronze.drug_master", [])
        self._inventory_snapshot = data.get("pharma_bronze.inventory_snapshot", [])
        self._demand_history = data.get("pharma_bronze.demand_history", [])

        # Build drug lookup
        self._drugs_by_id = {d["drug_id"]: d for d in self._drug_master}
        self._snapshots_by_id = {s["drug_id"]: s for s in self._inventory_snapshot}

        # Build demand distributions per drug (mean, std from historical data)
        self._demand_params: dict[str, tuple[float, float]] = {}
        for did in self._drugs_by_id:
            demands = [
                h["quantity_dispensed"]
                for h in self._demand_history
                if h["drug_id"] == did
            ]
            if len(demands) >= 2:
                mu = float(np.mean(demands))
                sigma = float(np.std(demands, ddof=1))
            else:
                mu, sigma = 10.0, 3.0
            self._demand_params[did] = (mu, max(sigma, 0.1))

        self._drug_ids = list(self._drugs_by_id.keys())
        self._fixed_drug_id = drug_id
        self._episode_length = episode_length

        # ── Spaces ────────────────────────────────────────────────────────
        # State: [stock_ratio, expiry_ratio, demand_cv, lead_time_ratio, pending_order_ratio]
        self.observation_space = spaces.Box(
            low=np.array([0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32),
            high=np.array([2.0, 1.0, 3.0, 1.0, 2.0], dtype=np.float32),
        )

        # Actions: 5 discrete
        self.action_space = spaces.Discrete(5)

        # Internal state (set in reset)
        self._drug: dict = {}
        self._snap: dict = {}
        self._step_count = 0
        self._stock = 0.0
        self._days_to_expiry = 0
        self._pending_orders: list[tuple[int, float]] = []  # (arrival_day, qty)
        self._total_reward = 0.0
        self._demand_mu = 0.0
        self._demand_sigma = 0.0

    def _get_obs(self) -> np.ndarray:
        """Build the normalized observation vector."""
        max_stock = self._drug["max_stock"]
        stock_ratio = self._stock / max_stock if max_stock > 0 else 0.0
        expiry_ratio = min(self._days_to_expiry / 365.0, 1.0)
        demand_cv = self._demand_sigma / self._demand_mu if self._demand_mu > 0 else 0.0
        lead_time_ratio = self._drug["lead_time_days"] / 14.0
        pending_qty = sum(qty for _, qty in self._pending_orders)
        pending_ratio = pending_qty / max_stock if max_stock > 0 else 0.0

        return np.array(
            [stock_ratio, expiry_ratio, demand_cv, lead_time_ratio, pending_ratio],
            dtype=np.float32,
        )

    def reset(
        self,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict]:
        """Reset the environment to a new episode.

        Randomly picks a drug (or uses the fixed one), randomizes initial
        stock and expiry to create diverse training scenarios.
        """
        super().reset(seed=seed)

        # Pick drug
        if self._fixed_drug_id:
            did = self._fixed_drug_id
        else:
            did = self._drug_ids[self.np_random.integers(0, len(self._drug_ids))]

        self._drug = self._drugs_by_id[did]
        self._snap = self._snapshots_by_id.get(did, {})
        self._demand_mu, self._demand_sigma = self._demand_params.get(did, (10.0, 3.0))

        # Randomize initial conditions for diverse training
        max_stock = self._drug["max_stock"]
        self._stock = float(self.np_random.integers(
            int(max_stock * 0.05), int(max_stock * 0.9) + 1
        ))
        self._days_to_expiry = int(self.np_random.integers(5, 180))

        self._pending_orders = []
        self._step_count = 0
        self._total_reward = 0.0

        return self._get_obs(), {"drug_id": did, "drug_name": self._drug["name"]}

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict]:
        """Simulate one day with normalized reward shaping.

        Reward design (all normalized by max_stock so scale is consistent):
          - Shortage penalty:  -5.0 per unit of unmet demand (strong!)
          - Wastage penalty:   -3.0 per unit that expires
          - Ordering cost:     -0.1 per unit ordered (small, don't discourage ordering)
          - Healthy stock:     +1.0 per day if stock covers next lead_time days
          - Survival bonus:    +0.5 per day with zero shortage

        Args:
            action: 0=URGENT, 1=STANDARD, 2=HOLD, 3=REDUCE, 4=DO_NOT_ORDER

        Returns:
            (observation, reward, terminated, truncated, info)
        """
        self._step_count += 1
        lead_time = self._drug["lead_time_days"]
        max_stock = self._drug["max_stock"]

        # ── 1. Receive any pending orders that arrive today ───────────────
        new_pending = []
        for arrival_day, qty in self._pending_orders:
            if arrival_day <= self._step_count:
                self._stock = min(self._stock + qty, max_stock)
            else:
                new_pending.append((arrival_day, qty))
        self._pending_orders = new_pending

        # ── 2. Calculate order quantity based on action ───────────────────
        safety_stock = Z_95 * self._demand_sigma * math.sqrt(lead_time)
        lead_time_demand = self._demand_mu * lead_time

        if action == 0:  # URGENT_ORDER
            order_qty = lead_time_demand + 2 * safety_stock
        elif action == 1:  # STANDARD_ORDER
            order_qty = lead_time_demand + safety_stock
        elif action == 3:  # REDUCE_ORDER
            order_qty = lead_time_demand * 0.5
        else:  # HOLD (2) or DO_NOT_ORDER (4)
            order_qty = 0

        order_qty = max(0, round(order_qty))
        order_qty = min(order_qty, max(0, round(max_stock - self._stock)))

        # Place order (arrives after lead_time days)
        if order_qty > 0:
            self._pending_orders.append(
                (self._step_count + lead_time, float(order_qty))
            )

        # ── 3. Simulate daily demand ─────────────────────────────────────
        daily_demand = max(0, self.np_random.normal(self._demand_mu, self._demand_sigma))
        daily_demand = round(daily_demand)

        # ── 4. Calculate shortage ────────────────────────────────────────
        shortage = max(0, daily_demand - self._stock)
        self._stock = max(0, self._stock - daily_demand)

        # ── 5. Track expiry ──────────────────────────────────────────────
        self._days_to_expiry -= 1
        wastage = 0.0

        if self._days_to_expiry <= 0:
            # Drug expired — remaining stock is wasted, NO free refill!
            wastage = self._stock
            self._stock = 0.0
            # New batch available to order (resets expiry window for incoming orders)
            self._days_to_expiry = int(self.np_random.integers(60, 180))

        # ── 6. Calculate NORMALIZED reward ───────────────────────────────
        # All penalties normalized by max_stock so scale is ~[-10, +2] per step
        norm = max_stock if max_stock > 0 else 1.0

        # Core penalties (normalized)
        shortage_penalty = -5.0 * (shortage / norm)   # Strong: don't run out!
        wastage_penalty = -3.0 * (wastage / norm)     # Medium: don't waste
        order_cost = -0.1 * (order_qty / norm)        # Small: ordering is OK

        # Shaping bonuses
        stock_ratio = self._stock / max_stock if max_stock > 0 else 0.0
        days_of_supply = self._stock / self._demand_mu if self._demand_mu > 0 else 999

        # Bonus for having enough stock to cover the lead time
        if days_of_supply >= lead_time:
            healthy_bonus = 1.0
        elif days_of_supply >= lead_time * 0.5:
            healthy_bonus = 0.3
        else:
            healthy_bonus = -0.5  # dangerously low stock

        # Bonus for zero shortage today
        survival_bonus = 0.5 if shortage == 0 else 0.0

        # Penalty for overstocking (wastes capacity)
        overstock_penalty = -0.3 * max(0, stock_ratio - 0.85)

        reward = (
            shortage_penalty
            + wastage_penalty
            + order_cost
            + healthy_bonus
            + survival_bonus
            + overstock_penalty
        )

        self._total_reward += reward

        # ── 7. Check termination ─────────────────────────────────────────
        truncated = self._step_count >= self._episode_length

        info = {
            "day": self._step_count,
            "stock": self._stock,
            "demand": daily_demand,
            "shortage": shortage,
            "wastage": wastage,
            "order_qty": order_qty,
            "action_name": ACTION_NAMES[action],
            "reward": round(reward, 3),
            "total_reward": round(self._total_reward, 2),
            "days_to_expiry": self._days_to_expiry,
        }

        return self._get_obs(), reward, False, truncated, info

    def render(self):
        """Print current state for debugging."""
        print(
            f"Day {self._step_count:3d} | "
            f"Stock: {self._stock:6.0f} | "
            f"Expiry: {self._days_to_expiry:3d}d | "
            f"Pending: {sum(q for _, q in self._pending_orders):5.0f} | "
            f"Reward: {self._total_reward:8.1f}"
        )


# ── Multi-drug wrapper ──────────────────────────────────────────────────────

class MultiDrugPharmaEnv(gym.Env):
    """Wrapper that trains across ALL drugs by randomly sampling one per episode.

    This produces a more general policy that works for any drug profile.
    """

    metadata = {"render_modes": ["human"]}

    def __init__(self, episode_length: int = 90, ontology_path: str | Path | None = None):
        super().__init__()
        self._inner = PharmaInventoryEnv(
            drug_id=None,  # random drug each episode
            episode_length=episode_length,
            ontology_path=ontology_path,
        )
        self.observation_space = self._inner.observation_space
        self.action_space = self._inner.action_space

    def reset(self, seed=None, options=None):
        return self._inner.reset(seed=seed, options=options)

    def step(self, action):
        return self._inner.step(action)

    def render(self):
        self._inner.render()
