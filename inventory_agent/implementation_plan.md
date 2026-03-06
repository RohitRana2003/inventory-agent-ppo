# Pharmaceutical Inventory Agent — Implementation Plan

## Goal

Build a proper DeepAgents PoC for pharmaceutical inventory management with RL-based ordering.
The agent manages drug inventory, minimizes wastage from expiry, prevents shortages, and uses a
PPO-style reward heuristic for optimal order decisions.

---

## Lessons Learned from [log_analyzer/](file:///c:/Users/RLE2094/Desktop/deep_agentss/log_analyzer/agent.py#173-314)

These mistakes will NOT be repeated:

| Mistake | What Happened | Fix in `inventory_agent/` |
|---|---|---|
| **HITL complexity** | Added checkpointer, interrupt loop, resume payload format — caused multiple crashes | No HITL. Agent writes files directly |
| **Custom ContextManagementMiddleware** | Wrote 150+ lines of custom middleware when `SummarizationMiddleware` already handles this | Don't write custom middleware — rely on built-in |
| **Custom FilesystemBackend wrapper** | 200+ lines wrapping `FilesystemBackend` in [log_backend.py](file:///c:/Users/RLE2094/Desktop/deep_agentss/log_analyzer/backends/log_backend.py) when not needed for local files | Use `FilesystemBackend` directly or no backend (default) |
| **Subagent prompts from .md files** | Extra complexity loading prompts from separate files + stripping YAML frontmatter | Inline prompts directly in the subagent dicts — matches official docs |
| **File path issues** | Agent wrote to `/error_report.md` and `/workspace/` — never found | Clear instruction in system prompt + use default backend |
| **Too many subagents** | 3 subagents for 3 dummy log files — overkill, caused Ollama OOM | 2 focused subagents max: inventory_analyst + rl_optimizer |
| **context_manager.py** | Custom middleware that conflicted with SummarizationMiddleware | Removed entirely |
| **`run.py` too complex** | 350+ lines with HITL, streaming, interrupt handling | Simple `main.py` < 80 lines |

---

## Proposed Architecture

```
User: "Audit current inventory and recommend orders"
    │
    ▼
┌─────────────────────────────────────────────────────┐
│          ORCHESTRATOR (create_deep_agent)            │
│                                                      │
│  System prompt: pharma inventory expert              │
│  Tools: get_inventory_status                         │
│  Memory: /AGENTS.md                                  │
│  Skills: /skills/inventory-audit/                    │
│                                                      │
│  Spawns → inventory_analyst (via task tool)           │
│  Spawns → rl_optimizer     (via task tool)            │
└──────────┬──────────────────────┬────────────────────┘
           │                      │
           ▼                      ▼
┌────────────────────┐  ┌───────────────────────────┐
│ inventory_analyst  │  │ rl_optimizer              │
│                    │  │                           │
│ Tools:             │  │ Tools:                    │
│  flag_expiry_alerts│  │  rl_order_decision        │
│  calc_wastage_risk │  │                           │
│                    │  │ PPO-style policy:         │
│ Returns: risk JSON │  │  State → Action → Reward  │
└────────────────────┘  └───────────────────────────┘
```

---

## Proposed Changes

### Core Entry Point

#### [NEW] [main.py](file:///c:/Users/RLE2094/Desktop/deep_agentss/inventory_agent/main.py)

Simple entry point (~80 lines). No HITL, no custom middleware, no streaming complexity.
- Arg parsing: `--model`, `--query`
- Creates the agent via `create_inventory_agent()`
- `agent.invoke({"messages": [...]})` — prints final response

---

### Agent Factory

#### [NEW] [agent.py](file:///c:/Users/RLE2094/Desktop/deep_agentss/inventory_agent/agent.py)

Single factory function `create_inventory_agent()`:
- System prompt: pharma inventory expert with RL context
- 2 subagents: `inventory_analyst`, `rl_optimizer` (inline dicts, NOT loaded from files)
- 1 tool: `get_inventory_status` (quick lookup for the orchestrator)
- Skills: `/skills/inventory-audit/`
- Memory: `/AGENTS.md`
- NO custom middleware, NO custom backend (use default `FilesystemBackend`)

---

### Custom Tools

#### [NEW] [tools.py](file:///c:/Users/RLE2094/Desktop/deep_agentss/inventory_agent/tools.py)

Four focused tools:

1. **`get_inventory_status(drug_id?)`** — Returns current stock levels, expiry dates, demand rates for all drugs (or one specific drug). Used by orchestrator.
2. **`flag_expiry_alerts(days_threshold?)`** — Scans all drugs, flags those expiring within N days. Used by `inventory_analyst`.
3. **`calculate_wastage_risk(drug_id)`** — Projects wastage for a drug based on current stock vs demand rate vs days-to-expiry. Used by `inventory_analyst`.
4. **`rl_order_decision(drug_id)`** — Runs PPO reward shaping: computes state vector, applies Newsvendor policy with safety stock at 95% service level, returns action + recommended qty + reward estimate. Used by `rl_optimizer`.

---

### Mock Data

#### [NEW] [mock_data.py](file:///c:/Users/RLE2094/Desktop/deep_agentss/inventory_agent/mock_data.py)

Pre-loaded inventory with 5 drugs designed to trigger different RL decisions:

| Drug | Stock | Expiry | Daily Demand | Lead Time | Expected RL Action |
|---|---|---|---|---|---|
| Amoxicillin 500mg | 320 | +12 days | 30/day | 5 days | REDUCE_ORDER (excess near expiry) |
| Insulin Glargine | 55 | +60 days | 8/day | 7 days | STANDARD_ORDER (below reorder) |
| Paracetamol 500mg | 1200 | +180 days | 50/day | 3 days | HOLD (well stocked) |
| Metformin 850mg | 90 | +8 days | 6/day | 3 days | DO_NOT_ORDER (expires before useful) |
| Atorvastatin 20mg | 400 | +365 days | 12/day | 4 days | HOLD (long shelf, adequate stock) |

---

### Domain Knowledge

#### [NEW] [AGENTS.md](file:///c:/Users/RLE2094/Desktop/deep_agentss/inventory_agent/AGENTS.md)

Pharma inventory domain knowledge:
- Drug classification, shelf life rules, cold chain requirements
- Regulatory context (DSCSA, FDA expiry rules)
- RL reward function explanation
- Demand patterns, safety stock formula

#### [NEW] [skills/inventory-audit/SKILL.md](file:///c:/Users/RLE2094/Desktop/deep_agentss/inventory_agent/skills/inventory-audit/SKILL.md)

Step-by-step audit skill:
1. Get full inventory status
2. Flag expiry alerts (≤14 days)
3. Calculate wastage risk for flagged drugs
4. Run RL optimizer for each drug
5. Compile action report

---

### Supporting Files

#### [NEW] [requirements.txt](file:///c:/Users/RLE2094/Desktop/deep_agentss/inventory_agent/requirements.txt)

```
deepagents>=0.1.0
langchain-ollama>=0.3.0
```

#### [NEW] [__init__.py](file:///c:/Users/RLE2094/Desktop/deep_agentss/inventory_agent/__init__.py)

Empty init.

---

## Verification Plan

### Automated
```bash
cd c:\Users\RLE2094\Desktop\deep_agentss
python -m inventory_agent.main --model "ollama:qwen3-coder:480b-cloud" "Audit inventory and flag drugs at risk of expiry"
```

### Manual
- Verify agent plans with `write_todos` first
- Verify subagent delegation happens (inventory_analyst → rl_optimizer)
- Verify final report is written to VFS as `inventory_report.md`
- Verify no HITL pauses, no crashes, no OOM
