"""Pharmaceutical Inventory Agent — main agent factory.

Creates a Deep Agent for pharma inventory management using:
  - create_deep_agent()    : core factory
  - SubAgent dicts         : 2 inline subagents (inventory_analyst, rl_optimizer)
  - Custom tools           : inventory-specific tools + RL ordering policy
  - MemoryMiddleware       : loads AGENTS.md domain knowledge
  - SkillsMiddleware       : loads inventory-audit SKILL.md on demand
  - FilesystemBackend      : default (no custom wrapper needed)

Usage:
    from inventory_agent.agent import create_inventory_agent

    agent = create_inventory_agent()
    result = agent.invoke({
        "messages": [{"role": "user", "content": "Audit inventory and recommend orders"}]
    })
"""
from __future__ import annotations

from typing import Any

from deepagents import create_deep_agent

from inventory_agent.tools import (
    calculate_wastage_risk,
    flag_expiry_alerts,
    get_inventory_status,
    rl_order_decision,
)


# Default model: Ollama/Qwen running locally — no API key required
DEFAULT_MODEL = "ollama:qwen3-coder:480b-cloud"


# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = """\
You are an expert pharmaceutical inventory management agent.

## Core Workflow
Always start by calling `write_todos` to plan your steps before doing any work.

1. `get_inventory_status()` → get a snapshot of all drugs (stock, expiry, demand)
2. Delegate to `inventory_analyst` → detailed expiry alerts and wastage risk analysis
3. Delegate to `rl_optimizer` → RL-based ordering decisions for each at-risk drug
4. Compile findings into a comprehensive inventory action report
5. `write_file` → save the report as `inventory_report.md`

## Decision Framework
- Drugs with <14 days to expiry: PRIORITY — always analyze these first
- Drugs below reorder point: CHECK — may need urgent restock
- Drugs with excess stock near expiry: RISK — potential wastage

## Output Standards
- Reports must be Markdown with: Executive Summary, Risk Table, RL Decisions, Recommendations
- Always use relative paths for file writes (e.g. `inventory_report.md`)
- Include drug IDs, stock levels, expiry dates, and RL action in every recommendation
- Keep responses concise — return summary tables, not raw tool outputs
"""


# ---------------------------------------------------------------------------
# Subagents (inline dicts — no external .md files needed)
# ---------------------------------------------------------------------------

def _build_subagents(model: str) -> list[dict[str, Any]]:
    """Build the two specialised subagent dicts."""

    inventory_analyst = {
        "name": "inventory_analyst",
        "description": (
            "Pharmaceutical inventory risk analyst. Scans all drugs for expiry alerts, "
            "calculates wastage projections, and quantifies financial risk. Use this subagent "
            "when you need detailed risk analysis before making ordering decisions."
        ),
        "system_prompt": """\
You are a pharmaceutical inventory risk analyst.

Your job is to:
1. Use `flag_expiry_alerts` to identify drugs expiring within 14 days
2. For each flagged drug, use `calculate_wastage_risk` to get detailed projections
3. Synthesize findings into a concise risk summary

Output format:
- Risk summary table (drug_id, name, days_to_expiry, wastage_units, wastage_cost, risk_level)
- Top 3 findings as bullet points
- Overall risk assessment (LOW / MODERATE / HIGH / CRITICAL)

Keep response under 400 words. Return structured data, NOT raw tool outputs.""",
        "tools": [flag_expiry_alerts, calculate_wastage_risk],
        "model": model,
    }

    rl_optimizer = {
        "name": "rl_optimizer",
        "description": (
            "RL-based inventory ordering optimizer. Uses PPO-style reward shaping with "
            "Newsvendor safety stock model to compute optimal order quantities for each drug. "
            "Use this subagent AFTER inventory_analyst has identified at-risk drugs."
        ),
        "system_prompt": """\
You are an RL-based pharmaceutical ordering optimizer.

Your job is to:
1. Run `rl_order_decision` for each drug ID you are given
2. Explain the RL state, action, and reward for each
3. Summarize all decisions in a table

Output format:
- Decision table (drug_id, name, action, order_qty, reward, rationale)
- Key insights (2-3 bullet points)
- Total estimated order cost

The RL policy uses:
  State:  (stock_ratio, expiry_ratio, demand_volatility)
  Action: URGENT_ORDER / STANDARD_ORDER / HOLD / REDUCE_ORDER / DO_NOT_ORDER
  Reward: -(wastage_penalty × wastage + shortage_penalty × shortage + cost × qty)

Keep response under 400 words. Focus on actionable decisions.""",
        "tools": [rl_order_decision],
        "model": model,
    }

    return [inventory_analyst, rl_optimizer]


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def create_inventory_agent(model: str | None = None) -> Any:
    """Create a Deep Agent for pharmaceutical inventory management.

    Args:
        model: LLM model string. Defaults to 'ollama:qwen3-coder:480b-cloud'.

    Returns:
        A compiled LangGraph graph ready to invoke/stream.
    """
    resolved_model = model or DEFAULT_MODEL
    subagents = _build_subagents(resolved_model)

    print("\n[*] Creating Pharmaceutical Inventory Agent...")
    print(f"    Model    : {resolved_model}")
    print(f"    Subagents: inventory_analyst, rl_optimizer")
    print(f"    Tools    : get_inventory_status, flag_expiry_alerts, calculate_wastage_risk, rl_order_decision")
    print(f"    Skills   : inventory-audit")
    print(f"    Memory   : AGENTS.md\n")

    return create_deep_agent(
        model=resolved_model,
        tools=[get_inventory_status],
        system_prompt=_SYSTEM_PROMPT,
        subagents=subagents,
        skills=["/skills/inventory-audit/"],
        memory=["/AGENTS.md"],
        name="pharma-inventory",
    )
