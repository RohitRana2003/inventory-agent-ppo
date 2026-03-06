# Pharmaceutical Inventory Agent — End-to-End Documentation

## Overview

A DeepAgents PoC that manages pharmaceutical drug inventory using an LLM orchestrator
with RL-based (PPO) ordering decisions. The system reads drug data from a single JSON file
(`pharma_ontology.json`), processes it through bronze/silver/gold data layers, and uses a
trained PPO neural network to decide optimal ordering actions.

---

## Project Structure

```
inventory_agent/
├── main.py                      # Entry point (CLI with --debug flag)
├── agent.py                     # DeepAgent factory (orchestrator + 2 subagents)
├── tools.py                     # 4 LangChain tools (inventory, alerts, wastage, RL)
├── pharma_ontology.json         # Single source of truth (schema + data)
├── requirements.txt             # Dependencies
├── AGENTS.md                    # Domain knowledge (loaded as agent memory)
├── __init__.py                  # Package init
│
├── rl/                          # PPO Reinforcement Learning module
│   ├── env.py                   # Gymnasium environment (PharmaInventoryEnv)
│   ├── train.py                 # PPO training + evaluation script
│   ├── ppo_pharma_policy.zip    # Trained neural network weights
│   └── __init__.py
│
└── skills/
    └── inventory-audit/
        └── SKILL.md             # Step-by-step audit skill instructions
```

---

## How to Run

### Prerequisites
```powershell
# Ollama must be running locally with qwen3-coder model
ollama serve
ollama pull qwen3-coder:480b-cloud

# Install dependencies
pip install -r inventory_agent/requirements.txt
```

### Run the Agent
```powershell
cd c:\Users\RLE2094\Desktop\deep_agentss

# Basic query
python -m inventory_agent.main "Audit inventory and recommend orders"

# Specific question
python -m inventory_agent.main "Which drugs are at CRITICAL risk?"

# With full debug logging (traces every LLM call, tool, subagent)
python -m inventory_agent.main --debug "Give me an overview of all drugs"
```

### Train the PPO Model
```powershell
# Train with defaults (50k timesteps)
python -m inventory_agent.rl.train

# Train longer + evaluate
python -m inventory_agent.rl.train --timesteps 500000 --eval

# Evaluate an existing model without retraining
python -m inventory_agent.rl.train --eval-only
```

---

## Architecture

```
User Query: "Audit inventory"
    │
    ▼
┌────────────────────────────────────────────────────────────┐
│              ORCHESTRATOR (main.py → agent.py)             │
│                                                            │
│  LLM: ollama:qwen3-coder:480b-cloud                       │
│  System Prompt: pharma inventory expert                    │
│  Tool: get_inventory_status                                │
│  Memory: AGENTS.md (domain knowledge)                      │
│  Skills: /skills/inventory-audit/SKILL.md                  │
│                                                            │
│  Spawns 2 subagents via DeepAgents task tool:              │
│    ├── inventory_analyst                                   │
│    └── rl_optimizer                                        │
└────────┬────────────────────────────┬──────────────────────┘
         │                            │
         ▼                            ▼
┌─────────────────────┐    ┌──────────────────────────────┐
│ inventory_analyst   │    │ rl_optimizer                 │
│                     │    │                              │
│ Tools:              │    │ Tool:                        │
│  flag_expiry_alerts │    │  rl_order_decision           │
│  calculate_wastage  │    │    │                         │
│                     │    │    ├─ builds state vector     │
│ Returns:            │    │    ├─ runs PPO neural net     │
│  risk summary JSON  │    │    ├─ computes reward         │
│                     │    │    └─ logs to JSON            │
└─────────────────────┘    └──────────────────────────────┘
```

---

## File-by-File Breakdown

### `main.py` — Entry Point

**What it does**: Parses CLI args, creates the agent, runs it, prints the response.

**Key feature**: `--debug` flag enables a custom `DetailedDebugHandler` callback that logs:
- Every message going INTO each LLM call (system prompt, user query, tool results)
- Every message coming OUT (AI content + tool call requests)
- Every tool invocation (name, input args, full output)
- Timestamps + elapsed time for each step
- Debug summary at the end (total LLM calls, tool calls, elapsed time)

---

### `agent.py` — Agent Factory

**What it does**: `create_inventory_agent()` builds a `create_deep_agent()` with:

| Component | Value |
|---|---|
| Model | `ollama:qwen3-coder:480b-cloud` |
| System Prompt | Pharma inventory expert with 5-step workflow |
| Own Tool | `get_inventory_status` (quick lookup for orchestrator) |
| Subagent 1 | `inventory_analyst` — risk analysis (has `flag_expiry_alerts` + `calculate_wastage_risk`) |
| Subagent 2 | `rl_optimizer` — ordering decisions (has `rl_order_decision`) |
| Skills | `/skills/inventory-audit/SKILL.md` |
| Memory | `/AGENTS.md` |

Subagents are defined as **inline dicts** (not loaded from external .md files) — matching the
official DeepAgents documentation pattern.

---

### `tools.py` — The 4 Tools

All tools read from `pharma_ontology.json` and implement the bronze → silver → gold
data transformation pipeline:

#### Tool 1: `get_inventory_status(drug_id?)`
- **Used by**: Orchestrator
- **Layer**: Bronze → Silver (`drug_inventory_enriched`)
- **What it does**: Joins `drug_master` + `inventory_snapshot` + `demand_history`,
  computes derived fields (stock_ratio, days_to_expiry, days_of_supply, risk_level)
- **Returns**: JSON array of all drugs (or one specific drug) with enriched data

#### Tool 2: `flag_expiry_alerts(days_threshold?)`
- **Used by**: `inventory_analyst` subagent
- **Layer**: Silver (risk_level DERIVED transformation)
- **What it does**: Scans all drugs, flags those expiring within N days (default: 14)
- **Returns**: Sorted array of alerts with projected wastage

#### Tool 3: `calculate_wastage_risk(drug_id)`
- **Used by**: `inventory_analyst` subagent
- **Layer**: Silver (`demand_features` AGGREGATION)
- **What it does**: Projects wastage/shortage using 30-day demand statistics with
  95% confidence intervals
- **Returns**: Detailed risk analysis with best/worst case scenarios

#### Tool 4: `rl_order_decision(drug_id)`
- **Used by**: `rl_optimizer` subagent
- **Layer**: Silver → Gold (`rl_state_vectors` → `inventory_action_report`)
- **What it does**:
  1. Builds RL state vector `[stock_ratio, expiry_ratio, demand_cv, lead_time_ratio, pending_ratio]`
  2. Loads trained PPO neural network from `rl/ppo_pharma_policy.zip`
  3. Runs inference: `model.predict(state_vector)` → action index
  4. Computes order qty based on action + safety stock formula
  5. Calculates reward: `R = -(W × wastage + S × shortage + C × qty)`
  6. Logs decision to `pharma_ontology.json` → `rl_agent_decisions` table
  7. Returns gold-layer action report JSON
- **Fallback**: If PPO model is missing, uses hand-coded Newsvendor + safety stock heuristic

---

### `pharma_ontology.json` — Single Source of Truth

A single JSON file containing BOTH the data schema AND the actual row data.
Follows the company's SAP reference file format.

#### Schema Section (nodes, relationships, table_mappings, column_mappings)
```
11 tables across 3 layers:
  BRONZE (5): drug_master, inventory_snapshot, demand_history, purchase_orders, rl_agent_decisions
  SILVER (4): drug_inventory_enriched, demand_features, rl_state_vectors, procurement_performance
  GOLD   (2): inventory_action_report, wastage_kpi

9 relationships (foreign keys between tables)
6 table_mappings (bronze → silver → gold lineage)
23 column_mappings (DIRECT, DERIVED, AGGREGATION transformations)
```

#### Data Section
```json
{
  "data": {
    "pharma_bronze.drug_master":         [5 drugs],
    "pharma_bronze.inventory_snapshot":   [5 snapshots],
    "pharma_bronze.demand_history":       [150 rows, 30 days × 5 drugs],
    "pharma_bronze.purchase_orders":      [5 historical POs],
    "pharma_bronze.rl_agent_decisions":   [logged PPO decisions]
  }
}
```

#### The 5 Drugs

| Drug ID | Name | Stock | Expiry | Daily Demand | Expected RL Action |
|---------|------|-------|--------|--------------|-------------------|
| D001 | Amoxicillin 500mg | 320 | ~10d | 30/day | DO_NOT_ORDER (excess near expiry) |
| D002 | Insulin Glargine 100U/mL | 55 | ~58d | 8/day | URGENT_ORDER (below reorder point) |
| D003 | Paracetamol 500mg | 1200 | ~179d | 50/day | HOLD (well stocked) |
| D004 | Metformin 850mg | 90 | ~6d | 6/day | DO_NOT_ORDER (expires before useful) |
| D005 | Atorvastatin 20mg | 400 | ~364d | 12/day | HOLD (long shelf, adequate stock) |

---

## The RL Pipeline (PPO)

### How It Works End-to-End

```
               TRAINING (offline, one-time)              INFERENCE (real-time, per query)
               ================================          ================================

pharma_ontology.json                                     User: "Run RL for D004"
        │                                                        │
        ▼                                                        ▼
┌─────────────────────┐                                  tools.py → rl_order_decision()
│  rl/env.py          │                                          │
│  PharmaInventoryEnv │                                  Build state vector:
│                     │                                  [0.225, 0.019, 0.403, 0.214, 0.5]
│  Simulates 90 days: │                                          │
│  • Daily demand     │                                          ▼
│  • Stock depletion  │                                  ┌─────────────────────────┐
│  • Expiry/wastage   │                                  │ PPO Neural Network      │
│  • Order arrivals   │                                  │ (loaded from .zip)      │
│  • Reward calc      │                                  │                         │
└────────┬────────────┘                                  │ [5] → [64] → [64] → [5]│
         │                                               │                         │
         ▼                                               │ Output: action_idx = 4  │
┌─────────────────────┐                                  │ → DO_NOT_ORDER          │
│  rl/train.py        │                                  └─────────────────────────┘
│  PPO Training       │                                          │
│                     │     saves to                              ▼
│  500,000 timesteps  │ ──────────→  rl/ppo_pharma_policy.zip   Compute order qty, reward
│  ~5,500 episodes    │                                          Log to JSON
│  ~775 seconds       │                                          Return action report
└─────────────────────┘
```

### State Vector (5 dimensions)

| Index | Name | Formula | Range | Meaning |
|-------|------|---------|-------|---------|
| 0 | stock_ratio | stock / max_stock | 0–2 | How full is the warehouse |
| 1 | expiry_ratio | days_to_expiry / 365 | 0–1 | How much shelf life remains |
| 2 | demand_cv | demand_std / demand_avg | 0–3 | How unpredictable is demand |
| 3 | lead_time_ratio | lead_time / 14 | 0–1 | How long orders take to arrive |
| 4 | pending_ratio | pending_orders / max_stock | 0–2 | How much is already on order |

### Action Space (5 discrete)

| Index | Action | Order Quantity |
|-------|--------|---------------|
| 0 | URGENT_ORDER | lead_time_demand + 2× safety_stock |
| 1 | STANDARD_ORDER | lead_time_demand + safety_stock |
| 2 | HOLD | 0 |
| 3 | REDUCE_ORDER | lead_time_demand × 0.5 |
| 4 | DO_NOT_ORDER | 0 |

### Reward Function

```
R = -(shortage_penalty) + -(wastage_penalty) + -(order_cost) + bonuses

Where:
  shortage_penalty  = -5.0 × (shortage / max_stock)    ← Strong: don't run out!
  wastage_penalty   = -3.0 × (wastage / max_stock)     ← Medium: don't waste
  order_cost        = -0.1 × (order_qty / max_stock)    ← Small: ordering is OK
  healthy_bonus     = +1.0 if days_of_supply ≥ lead_time
  survival_bonus    = +0.5 if zero shortage today
  overstock_penalty = -0.3 × max(0, stock_ratio - 0.85)
```

### Neural Network Architecture

```
Input Layer:  5 neurons  (state vector)
        ↓
Hidden Layer: 64 neurons (ReLU activation)
        ↓
Hidden Layer: 64 neurons (ReLU activation)
        ↓
Output Layer: 5 neurons  (action probabilities via Softmax)

Total parameters: ~8,500 learned weights
Inference time:   < 1 millisecond
```

### Heuristic Fallback

If the PPO model file (`ppo_pharma_policy.zip`) is missing or `stable-baselines3` is not
installed, `tools.py` automatically falls back to a hand-coded Newsvendor + safety stock
heuristic that uses if/else rules to pick actions. This ensures the agent always works.

---

## Data Flow: What Happens When You Ask a Question

```
Step 1: User runs:
        python -m inventory_agent.main "Which drugs are at CRITICAL risk?"

Step 2: main.py parses args, calls create_inventory_agent()

Step 3: agent.py builds the DeepAgent:
        • Loads system prompt (pharma expert instructions)
        • Registers get_inventory_status as orchestrator tool
        • Creates 2 subagent dicts (inventory_analyst, rl_optimizer)
        • Loads AGENTS.md as memory, SKILL.md as skill

Step 4: agent.invoke() sends user query to LLM (Qwen via Ollama)

Step 5: LLM Call #1 — Orchestrator plans:
        INPUT:  [system_prompt, user_query]
        OUTPUT: "I need to call get_inventory_status"

Step 6: Tool Call — get_inventory_status()
        • Reads pharma_ontology.json → drug_master + inventory_snapshot
        • Joins tables, computes enriched fields (stock_ratio, etc.)
        • Returns JSON array of all 5 drugs with risk levels

Step 7: LLM Call #2 — Orchestrator analyzes tool result:
        INPUT:  [system_prompt, user_query, tool_call, tool_result]
        OUTPUT: "D004 is CRITICAL. Here's the summary..."

Step 8: Response printed to console
```

For a full audit query, the LLM also delegates to subagents (Steps 5-7 repeat
for each subagent with their own tools).

---

## Debug Logging

Run with `--debug` to see every internal step:

```
================================================================================
  [LLM CALL #1]  [21:16:17.306]  elapsed=0.0s
  Model: ChatOllama
================================================================================
  >>> INPUT MESSAGES (batch 0, 2 messages):
    |  [0] [SYS] system: You are an expert pharmaceutical...
    |  [1] [USR] human: Which drugs are at CRITICAL risk?

  <<< LLM OUTPUT  [21:16:32.408]  elapsed=15.1s
    | [AI] Content: (no text)
    | TOOL CALLS REQUESTED (1):
    |   -> get_inventory_status({})

  +--------------------------------------------+
  | [TOOL #1]: get_inventory_status
  | Input: {}
  | Output: [{D001...}, {D002...}, ...]
  +--------------------------------------------+

================================================================================
  [LLM CALL #2]  [21:16:32.631]  elapsed=15.3s
================================================================================
  >>> INPUT MESSAGES (batch 0, 4 messages):
    |  [0] [SYS] system: ...
    |  [1] [USR] human: Which drugs are at CRITICAL risk?
    |  [2] [AI]  ai: TOOL_CALLS: [get_inventory_status]
    |  [3] [TOOL] tool: [{...all 5 drugs...}]

  <<< LLM OUTPUT  [21:16:36.921]  elapsed=19.6s
    | [AI] Content: D004 Metformin is CRITICAL...

================================================================================
  [DEBUG SUMMARY]
  Total LLM calls : 2
  Total tool calls: 1
  Total elapsed   : 19.6s
================================================================================
```

---

## Key Design Decisions

| Decision | Why |
|---|---|
| **No HITL** | 
| **No custom middleware** | Built-in SummarizationMiddleware handles context |
| **Inline subagent prompts** | Loading from .md files added unnecessary complexity |
| **Single JSON file** | Schema + data in one place = no mock_data.py to sync |
| **PPO with heuristic fallback** | Works without torch/stable-baselines3 installed |
| **Lazy model loading** | PPO .zip only loaded on first rl_order_decision call |
| **Normalized rewards** | Raw drug penalties varied 100x across drugs, causing training collapse |
