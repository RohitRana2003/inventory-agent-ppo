"""Deep Agent Log Analyzer — main agent factory.

Creates a fully-featured Deep Agent for log analysis using every major
concept from the DeepAgents framework:

  - create_deep_agent()       : core factory (returns CompiledStateGraph)
  - FilesystemBackend          : pluggable file storage (local → AWS swap)
  - MemoryMiddleware           : loads AGENTS.md into system prompt at startup
  - SkillsMiddleware           : injects SKILL.md context on demand
  - SubAgentMiddleware         : delegates specialized tasks to isolated subagents
  - SummarizationMiddleware    : auto-compresses long log contexts
  - TodoListMiddleware          : built-in planning for every task
  - Custom tools               : log-specific parsing and stat functions

Usage:
    from log_analyzer.agent import create_log_analyzer_agent

    agent = create_log_analyzer_agent()  # uses dummy logs
    result = agent.invoke({
        "messages": [{"role": "user", "content": "Find all errors from the last hour"}]
    })

    # Or with streaming:
    for chunk in agent.stream({"messages": [...]}):
        print(chunk)
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Literal

from deepagents import create_deep_agent
from deepagents.middleware.subagents import SubAgent

from log_analyzer.backends.log_backend import get_log_backend
from log_analyzer.context_manager import ContextManagementMiddleware
from log_analyzer.tools.log_tools import (
    extract_errors_from_file,
    generate_time_report,
    parse_lambda_log_entry,
    summarize_error_stats,
)

# ---------------------------------------------------------------------------
# Paths & Model
# ---------------------------------------------------------------------------

LOG_ANALYZER_DIR = Path(__file__).parent.resolve()
DUMMY_LOGS_DIR = LOG_ANALYZER_DIR / "dummy_logs"
SKILLS_DIR = LOG_ANALYZER_DIR / "skills"
SUBAGENTS_DIR = LOG_ANALYZER_DIR / "subagents"

# Default model: Ollama/Qwen running locally — no API key required.
# Ollama must be running: https://ollama.ai
# Change this string to any model you have pulled, e.g.:
#   "ollama:llama3.2"       "ollama:mistral"   "ollama:phi3.5"
#   "ollama:qwen2.5:7b"     "ollama:codellama"
# To use a cloud model instead:
#   ANTHROPIC_API_KEY=...   model="anthropic:claude-sonnet-4-5-20250929"
#   OPENAI_API_KEY=...      model="openai:gpt-4o"
DEFAULT_OLLAMA_MODEL = "ollama:qwen3-coder:480b-cloud"


# ---------------------------------------------------------------------------
# System prompt (prepended to the base DeepAgents prompt)
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = """\
You are an expert log analysis agent specialising in AWS Lambda and cloud application logs.

## Core Workflow
Always start by calling `write_todos` to break the task into explicit steps before doing any work.
1. `glob` / `ls` → discover available log files
2. `grep` → search for patterns efficiently (NEVER read entire large log files)
3. `parse_lambda_log_entry` → parse individual lines for structured fields
4. `extract_errors_from_file` → bulk error extraction from a single file
5. `summarize_error_stats` → aggregate stats across the whole log directory
6. `generate_time_report` → hourly bucketed view for anomaly/trend analysis
7. Delegate to subagents:
   - **error_analyzer**       → root cause analysis of specific errors
   - **pattern_detector**     → cross-file trends, cascades, recurring patterns
   - **remediation_advisor**  → actionable fix plans (requires human approval)
8. `write_file` → always save final reports (never just print them)

## Context Management
- Logs can be hundreds of MB. Never load an entire file; always `grep` first.
- For very long analyses, write intermediate summaries to files and reference them.
- SummarizationMiddleware will automatically compress old context — this is normal.
- Previous analysis sessions are stored in the backend; use `read_file` to retrieve past reports.

## Output Standards
- All reports must be Markdown files with: Summary, Error Table, Trends, Recommendations.
- Filenames: error_report.md, trace_<id>.md, anomaly_report.md, log_summary_<date>.md
- Always include timestamp, requestId, and severity in every reported error.
- **IMPORTANT**: When writing files, always use relative paths like `error_report.md` or
  `reports/error_report.md`. NEVER use absolute paths like `/error_report.md` or
  `/workspace/error_report.md`. Files are written relative to the backend root directory.
"""


# ---------------------------------------------------------------------------
# Subagent loader
# ---------------------------------------------------------------------------

def _load_subagent_prompt(name: str) -> str:
    """Load a subagent prompt from its markdown file, stripping YAML frontmatter."""
    path = SUBAGENTS_DIR / f"{name}.md"
    if not path.exists():
        return f"You are the {name} subagent for log analysis."
    text = path.read_text(encoding="utf-8")
    # Strip YAML frontmatter (--- ... ---)
    if text.startswith("---"):
        parts = text.split("---", 2)
        if len(parts) >= 3:
            return parts[2].strip()
    return text.strip()


def _load_subagents(tools: list[Any], model: str | None = None) -> list[SubAgent]:
    """Build the three specialised subagent specs.

    Each subagent is given the same model as the main agent so all
    inference happens through the same Ollama instance (or cloud provider).
    """
    # ----- error_analyzer -----
    error_analyzer: SubAgent = {
        "name": "error_analyzer",
        "description": (
            "Deep error analysis specialist. Use for root cause investigation of specific "
            "errors, stack trace parsing, and error classification by type and severity."
        ),
        "system_prompt": _load_subagent_prompt("error_analyzer"),
        "tools": [parse_lambda_log_entry, extract_errors_from_file],
        "skills": ["/skills/identify-errors/"],
        "model": model,
    }

    # ----- pattern_detector -----
    pattern_detector: SubAgent = {
        "name": "pattern_detector",
        "description": (
            "Cross-file pattern analysis specialist. Use for detecting trends, error spikes, "
            "cascades, and systemic issues across multiple log files and time windows."
        ),
        "system_prompt": _load_subagent_prompt("pattern_detector"),
        "tools": [summarize_error_stats, generate_time_report],
        "skills": ["/skills/anomaly-detection/"],
        "model": model,
    }

    # ----- remediation_advisor -----
    remediation_advisor: SubAgent = {
        "name": "remediation_advisor",
        "description": (
            "Remediation and playbook specialist. Use AFTER errors are identified to get "
            "actionable fix plans and operational runbooks. Will ask for human approval "
            "before writing remediation scripts."
        ),
        "system_prompt": _load_subagent_prompt("remediation_advisor"),
        "tools": [parse_lambda_log_entry],
        "skills": ["/skills/summarize-logs/"],
        "model": model,
    }

    return [error_analyzer, pattern_detector, remediation_advisor]


# ---------------------------------------------------------------------------
# Main factory
# ---------------------------------------------------------------------------

def create_log_analyzer_agent(
    log_dir: str | None = None,
    source: Literal["local", "aws"] = "local",
    *,
    model: str | None = None,
    **aws_kwargs: Any,
):
    """Create a Deep Agent for log analysis.

    Defaults to Ollama/Qwen (local, no API key). Change `source` from
    "local" to "aws" to switch to real AWS CloudWatch logs.

    Args:
        log_dir: Path to log directory. Defaults to log_analyzer/dummy_logs/.
        source: Backend source — "local" for filesystem, "aws" for CloudWatch.
        model: LLM model string. Defaults to DEFAULT_OLLAMA_MODEL
               ("ollama:qwen2.5-coder"). Ollama must be running locally.
               Examples: "ollama:llama3.2", "ollama:mistral",
               "anthropic:claude-sonnet-4-5-20250929", "openai:gpt-4o".
        **aws_kwargs: Passed to AWSLambdaLogBackend (log_group, region, etc.)

    Returns:
        A compiled LangGraph graph (CompiledStateGraph) ready to invoke/stream.

    Examples:
        # Local Ollama (default - no API key needed)
        agent = create_log_analyzer_agent()

        # Specific Ollama model
        agent = create_log_analyzer_agent(model="ollama:llama3.2")

        # Switch to AWS CloudWatch
        agent = create_log_analyzer_agent(
            source="aws",
            log_group="/aws/lambda/order-processor",
            region="us-east-1",
        )

        # Cloud model
        agent = create_log_analyzer_agent(model="openai:gpt-4o")
    """
    # Resolve model: use provided value or default to local Ollama/Qwen
    resolved_model = model or DEFAULT_OLLAMA_MODEL
    resolved_log_dir = log_dir or str(DUMMY_LOGS_DIR)

    # ------------------------------------------------------------------ #
    # 1. Pluggable backend                                                 #
    #    Local  → LocalLogBackend (wraps FilesystemBackend)               #
    #    AWS    → AWSLambdaLogBackend stub (CloudWatch)                   #
    # ------------------------------------------------------------------ #
    backend = get_log_backend(
        source,
        root_dir=str(LOG_ANALYZER_DIR),
        log_dir=resolved_log_dir,
        **aws_kwargs,
    )

    # ------------------------------------------------------------------ #
    # 2. Custom log analysis tools                                         #
    # ------------------------------------------------------------------ #
    custom_tools = [
        parse_lambda_log_entry,
        extract_errors_from_file,
        summarize_error_stats,
        generate_time_report,
    ]

    # ------------------------------------------------------------------ #
    # 3. Skills — loaded by SkillsMiddleware from SKILL.md files           #
    #    Paths are relative to the backend root (log_analyzer/)           #
    # ------------------------------------------------------------------ #
    skills = [
        "/skills/identify-errors/",
        "/skills/trace-request/",
        "/skills/anomaly-detection/",
        "/skills/summarize-logs/",
    ]

    # ------------------------------------------------------------------ #
    # 4. Memory — AGENTS.md injected into system prompt via MemoryMiddleware
    # ------------------------------------------------------------------ #
    memory = ["/AGENTS.md"]

    # ------------------------------------------------------------------ #
    # 5. Subagents — isolated context windows per specialisation           #
    #    Each subagent uses the same Ollama model for consistency          #
    # ------------------------------------------------------------------ #
    subagents = _load_subagents(custom_tools, model=resolved_model)



    # ------------------------------------------------------------------ #
    # 7. Context Management Middleware                                     #
    #    - Monitors msg/token count before every LLM call                 #
    #    - Saves full raw history to local files when exceeding threshold  #
    #    - Provides recall_context tool to retrieve offloaded context      #
    #    Works WITH SummarizationMiddleware (which compresses in-memory)   #
    # ------------------------------------------------------------------ #
    context_mgr = ContextManagementMiddleware(
        context_dir=str(LOG_ANALYZER_DIR / "context_history"),
        msg_threshold=30,       # offload when >30 messages
        token_threshold=100_000, # offload when >100k estimated tokens
        keep_recent=8,          # always keep last 8 msgs in offloaded file
    )
    # Add recall_context tool so the agent can retrieve old context
    custom_tools.append(context_mgr._recall_tool)

    # ------------------------------------------------------------------ #
    # 8. create_deep_agent -- assembles everything into a LangGraph graph  #
    #                                                                      #
    # Middleware stack (in order):                                         #
    #   TodoListMiddleware              -> write_todos / read_todos        #
    #   MemoryMiddleware                -> AGENTS.md injected at startup   #
    #   SkillsMiddleware                -> SKILL.md files loaded on demand #
    #   FilesystemMiddleware            -> ls, read_file, write_file, grep #
    #   SubAgentMiddleware              -> task tool -> subagents           #
    #   SummarizationMiddleware         -> auto-compresses context         #
    #   PatchToolCallsMiddleware        -> normalises tool call edge cases #
    #   ContextManagementMiddleware     -> file-based context offloading   #
    # ------------------------------------------------------------------ #
    print("\n[*] Creating Deep Agent Log Analyzer...")
    print(f"    Source   : {source}")
    print(f"    Log dir  : {resolved_log_dir}")
    print(f"    Model    : {resolved_model}")

    print(f"    Context  : offload at >{context_mgr.msg_threshold} msgs or >{context_mgr.token_threshold:,} tokens")
    print(f"    History  : {context_mgr.context_dir}")
    print("    Subagents: error_analyzer, pattern_detector, remediation_advisor")
    print("    Skills   : identify-errors, trace-request, anomaly-detection, summarize-logs\n")

    return create_deep_agent(
        model=resolved_model,
        tools=custom_tools,
        system_prompt=_SYSTEM_PROMPT,
        skills=skills,
        memory=memory,
        subagents=subagents,
        backend=backend,
        middleware=[context_mgr],
        name="log-analyzer",
    )
