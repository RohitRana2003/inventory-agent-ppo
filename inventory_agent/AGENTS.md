# Pharmaceutical Inventory Domain Knowledge

## Drug Inventory Model

Each drug in the inventory has:
- **drug_id**: Unique identifier (D001-D005)
- **current_stock**: Units currently in warehouse
- **reorder_point**: Minimum stock before reorder is triggered
- **max_stock**: Maximum warehouse capacity
- **expiry_date**: Date drug expires (cannot be sold/used after)
- **daily_demand_avg / std**: Mean and standard deviation of daily consumption
- **lead_time_days**: Days between placing order and receiving shipment
- **unit_cost**: Purchase price per unit
- **wastage_penalty_per_unit**: Financial penalty per expired unit
- **shortage_penalty_per_unit**: Financial penalty per stockout unit

## RL Ordering Policy

The agent uses a **PPO-style reward shaping** approach:

### State Vector
- `stock_ratio` = current_stock / max_stock (0 to 1)
- `expiry_ratio` = days_to_expiry / 365 (0 to 1)
- `demand_volatility` = daily_demand_std / daily_demand_avg

### Action Space
| Action | When |
|---|---|
| URGENT_ORDER | Stock below safety stock, risk of stockout |
| STANDARD_ORDER | Stock below reorder point, time to replenish |
| HOLD | Stock adequate, no action needed |
| REDUCE_ORDER | High stock + approaching expiry |
| DO_NOT_ORDER | Stock expires before new order would arrive |

### Reward Function
`R = -(W × wastage + S × shortage + C × order_qty)`

Where W = wastage penalty, S = shortage penalty, C = unit cost.

### Safety Stock Formula
`safety_stock = z₀.₉₅ × σ_demand × √(lead_time)`

This ensures 95% probability of no stockout during lead time.

## Regulatory Context
- FDA 21 CFR Part 211: drugs past expiry date MUST be destroyed
- DSCSA (Drug Supply Chain Security Act): full traceability required
- Temperature excursions for cold-chain drugs (Insulin) require documentation

## Standard Workflow
1. `write_todos` → plan the audit
2. `get_inventory_status()` → snapshot of all drugs
3. `task(inventory_analyst, ...)` → risk analysis
4. `task(rl_optimizer, ...)` → ordering decisions
5. `write_file(inventory_report.md)` → save final report
