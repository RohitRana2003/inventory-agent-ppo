# How RL Works in Our Codebase — Complete Walkthrough

## The Big Picture

When you run:
```
python -m inventory_agent.main "Audit inventory"
```

The DeepAgent (LLM) handles the conversation. But when it needs to decide
"should I order more Metformin?", it calls the [rl_order_decision](file:///c:/Users/RLE2094/Desktop/deep_agentss/inventory_agent/tools.py#384-539) tool.
**That tool is where all the RL happens.** No LLM is involved in that calculation.

Let me trace EVERY step using **Metformin (D004)** as our example.

---

## Step 1: Data Loading (Bronze Layer)

The tool reads raw data from [pharma_ontology.json](file:///c:/Users/RLE2094/Desktop/deep_agentss/inventory_agent/pharma_ontology.json):

```
From drug_master:          From inventory_snapshot:      From demand_history:
  drug_id: D004              current_stock: 90             30 rows of daily demand
  reorder_point: 100         expiry_date: 2026-03-13       quantities: [5, 8, 4, 7, ...]
  max_stock: 400             batch_id: B-MET-2025-04
  unit_cost: $0.12
  wastage_penalty: $1.50
  shortage_penalty: $10.00
  lead_time: 3 days
```

This is just reading JSON. No RL yet.

---

## Step 2: Silver Transformations (Feature Engineering)

The tool computes derived features. This is like **feature engineering in ML**:

### 2a. Demand Statistics
```python
# From 30 days of demand history for D004:
quantities = [5, 8, 4, 7, 3, 9, 6, ...]   # 30 values

demand_avg_30d = mean(quantities)  = 5.83 units/day
demand_std_30d = stdev(quantities) = 2.35 units/day
cv_30d = std / avg                 = 2.35 / 5.83 = 0.403  (40% volatility)
```

### 2b. Enriched Inventory
```python
days_to_expiry = (2026-03-13) - (2026-03-06) = 7 days
stock_ratio    = 90 / 400                    = 0.225  (22.5% full)
days_of_supply = 90 / 5.83                   = 15.4 days worth
risk_level     = "CRITICAL"                  # because 7 days <= 10 days threshold
```

Still no RL. This is just data preparation.

---

## Step 3: Build the RL State Vector

**THIS is where RL begins.** We compress all the drug's situation into a
small array of normalized numbers between 0 and 1:

```python
state = [stock_ratio, expiry_ratio, demand_volatility, lead_time_ratio, days_since_order]
state = [0.225,       0.019,        0.403,             0.214,           0.5            ]
```

| Index | Name | Formula | Value | What it means |
|-------|------|---------|-------|---------------|
| 0 | stock_ratio | 90/400 | 0.225 | Only 22.5% of warehouse capacity used |
| 1 | expiry_ratio | 7/365 | 0.019 | Almost no shelf life left (1.9% of a year) |
| 2 | demand_volatility | 2.35/5.83 | 0.403 | Demand varies a lot (40%) |
| 3 | lead_time_ratio | 3/14 | 0.214 | Short lead time relative to max |
| 4 | days_since_order | simulated | 0.5 | Placeholder |

**Why normalize?** Same reason as in deep learning — so all features are on the
same scale. A neural network (in real PPO) needs this. Our heuristic doesn't
technically need it, but we build it this way so it's ready for PPO.

---

## Step 4: The Policy (State -> Action)

This is the **core of RL**: given a state, pick the best action.

### The Action Space (5 discrete actions)

```
0 = URGENT_ORDER     "Order immediately, expedite shipping"
1 = STANDARD_ORDER   "Place a regular order"
2 = HOLD             "Don't order, stock is fine"
3 = REDUCE_ORDER     "Order less than normal"
4 = DO_NOT_ORDER     "Definitely don't order"
```

### How Our Current Policy Decides (if/else heuristic)

```python
# Step 4a: Can new stock even arrive before expiry?
usable_horizon = days_to_expiry - lead_time
               = 7 - 3 = 4 days

# Step 4b: Safety stock calculation (Newsvendor model)
# "How much buffer do we need to survive the lead time with 95% confidence?"
safety_stock = 1.645 * std_demand * sqrt(lead_time)
             = 1.645 * 2.35 * sqrt(3)
             = 1.645 * 2.35 * 1.732
             = 6.7 units

# Step 4c: Decision cascade
if usable_horizon <= 0:               # Can stock arrive before expiry?
    -> DO_NOT_ORDER                   # No point ordering

elif stock > demand * days_to_expiry: # Do we have MORE stock than we can use?
    -> DO_NOT_ORDER                   # 90 > 5.83 * 7 = 40.8? YES!
                                      # ** THIS IS THE PATH D004 TAKES **
```

For Metformin D004, the policy hits the second check:
- Stock = 90 units
- Projected demand before expiry = 5.83 * 7 = 40.8 units
- 90 > 40.8 → YES, we have more stock than we'll ever use
- Excess = 90 - 40.8 = ~49 units will be wasted
- **Action: DO_NOT_ORDER** (ordering more would just increase waste)

### What a Real PPO Would Do Instead

Instead of if/else, a trained neural network would:
```python
# state_array = [0.225, 0.019, 0.403, 0.214, 0.5]
#                  ↓
#        [Input Layer: 5 neurons]
#                  ↓
#        [Hidden Layer: 64 neurons, ReLU]
#                  ↓
#        [Hidden Layer: 64 neurons, ReLU]
#                  ↓
#        [Output Layer: 5 neurons, Softmax]
#                  ↓
#     action_probabilities = [0.02, 0.05, 0.08, 0.03, 0.82]
#                                                      ↑
#                                    DO_NOT_ORDER wins with 82% probability
```

The neural net learned the same answer as our heuristic — but through trial and error,
not hand-coded rules.

---

## Step 5: Reward Calculation

After picking an action, we calculate **how good that decision was**:

```python
# The reward formula: R = -(W * wastage + S * shortage + C * order_qty)

# For D004 with action=DO_NOT_ORDER, qty=0:
projected_wastage  = (stock + qty) - (demand * expiry)
                   = (90 + 0) - (5.83 * 7)
                   = 90 - 40.81 = 49.19 units will expire

projected_shortage = max(0, demand * lead_time - stock)
                   = max(0, 5.83 * 3 - 90)
                   = max(0, -72.51) = 0  (no shortage, we have plenty)

reward = -(1.50 * 49.19 + 10.0 * 0 + 0.12 * 0)
       = -(73.78 + 0 + 0)
       = -73.78
```

**A reward of -73.78 means: this situation costs us $73.78 no matter what we do.**
The best action is the one with the LEAST negative reward (closest to 0).

### Why Not Order More?

What if we ordered 50 units instead?
```
reward = -(1.50 * (90+50 - 40.81) + 10.0 * 0 + 0.12 * 50)
       = -(1.50 * 99.19 + 0 + 6.0)
       = -(148.79 + 6.0) = -154.79   <-- MUCH WORSE!
```

Ordering makes it worse because those 50 extra units would also expire.

---

## Step 6: Log the Decision (Bronze Layer)

Every decision is saved back to [pharma_ontology.json](file:///c:/Users/RLE2094/Desktop/deep_agentss/inventory_agent/pharma_ontology.json):

```json
{
  "decision_id": "RLD-D004-202603061100",
  "drug_id": "D004",
  "state_vector": [0.225, 0.019, 0.403, 0.214, 0.5],
  "action": "DO_NOT_ORDER",
  "order_qty": 0,
  "reward": -73.78,
  "rationale": "Stock (90) exceeds projected demand..."
}
```

**Why log this?** Two reasons:
1. **Audit trail** — humans can review what the agent decided and why
2. **Training data** — if we add real PPO, these logged (state, action, reward)
   tuples become the dataset for retraining the policy

---

## Step 7: Return to the LLM (Gold Layer)

The tool returns a structured JSON to the LLM:
```json
{
  "drug_id": "D004",
  "name": "Metformin 850mg",
  "rl_action": "DO_NOT_ORDER",
  "recommended_order_qty": 0,
  "estimated_reward": -73.78,
  "expected_wastage_units": 49.2,
  "priority": "P1",
  "policy_rationale": "Stock exceeds projected demand before expiry..."
}
```

The LLM then takes this JSON and formats it into the nice Markdown table
you see in the final response.

---

## Summary: What Happens Where

```
User Query
    |
    v
[LLM]  "I need to check inventory"          <-- Language understanding
    |
    v
[LLM]  calls get_inventory_status tool       <-- Planning
    |
    v
[Tool] reads pharma_ontology.json            <-- Data access (Step 1)
    |
    v
[Tool] computes enriched inventory           <-- Feature engineering (Step 2)
    |
    v
[LLM]  "D004 is CRITICAL, let me analyze"   <-- Reasoning
    |
    v
[LLM]  calls rl_order_decision("D004")      <-- Delegation
    |
    v
[Tool] builds state vector [0.225, ...]      <-- RL STATE (Step 3)
[Tool] runs policy: if stock > demand...     <-- RL POLICY (Step 4)
[Tool] action = DO_NOT_ORDER                 <-- RL ACTION
[Tool] reward = -73.78                       <-- RL REWARD (Step 5)
[Tool] logs to JSON                          <-- RL LOGGING (Step 6)
[Tool] returns structured JSON               <-- Output (Step 7)
    |
    v
[LLM]  formats into Markdown table          <-- Presentation
    |
    v
User sees the final report
```

**The RL part (Steps 3-6) runs in < 1 millisecond.** The LLM parts take ~15s each.
