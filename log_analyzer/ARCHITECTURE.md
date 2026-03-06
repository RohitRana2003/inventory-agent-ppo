# Deep Agent Log Analyzer — Architecture

A complete end-to-end guide to every folder, file, and concept in this codebase.

---

## Table of Contents

1. [High-Level Architecture](#high-level-architecture)
2. [Project Structure](#project-structure)
3. [Data Flow](#data-flow)
4. [Entry Point: run.py](#entry-point-runpy)
5. [Agent Factory: agent.py](#agent-factory-agentpy)
6. [Middleware Pipeline](#middleware-pipeline)
7. [Custom Tools: tools/log_tools.py](#custom-tools-toolslog_toolspy)
8. [Pluggable Backends: backends/log_backend.py](#pluggable-backends-backendslog_backendpy)
9. [Context Management: context_manager.py](#context-management-context_managerpy)
10. [Persistent Memory: AGENTS.md](#persistent-memory-agentsmd)
11. [Skills (4 SKILL.md files)](#skills)
12. [Subagents (3 .md files)](#subagents)
13. [Dummy Logs: dummy_logs/](#dummy-logs)
14. [Human-in-the-Loop (HITL)](#human-in-the-loop-hitl)
15. [How to Switch to AWS](#how-to-switch-to-aws)
16. [DeepAgents vs Raw LangGraph](#deepagents-vs-raw-langgraph)

---

## High-Level Architecture

```mermaid
graph TB
    User["User (CLI)"] --> RunPy["run.py"]
    RunPy --> Agent["agent.py<br/>create_log_analyzer_agent()"]
    Agent --> DeepAgent["create_deep_agent()<br/>(DeepAgents Framework)"]

    DeepAgent --> MW["Middleware Pipeline"]
    MW --> TodoList["TodoListMiddleware<br/>write_todos / read_todos"]
    MW --> Memory["MemoryMiddleware<br/>Loads AGENTS.md"]
    MW --> Skills["SkillsMiddleware<br/>4 SKILL.md files"]
    MW --> FS["FilesystemMiddleware<br/>ls, read_file, grep, write_file"]
    MW --> SubAgents["SubAgentMiddleware<br/>3 specialist subagents"]
    MW --> Summarize["SummarizationMiddleware<br/>Auto-compresses context"]
    MW --> CtxMgr["ContextManagementMiddleware<br/>File-based offloading"]
    MW --> HITL["HumanInTheLoopMiddleware<br/>Approval before write_file"]

    DeepAgent --> LLM["Ollama / Qwen<br/>qwen3-coder:480b-cloud"]
    DeepAgent --> Tools["Custom Tools<br/>4 @tool functions"]
    DeepAgent --> Backend["Backend<br/>LocalLogBackend or AWSLambdaLogBackend"]

    SubAgents --> SA1["error_analyzer"]
    SubAgents --> SA2["pattern_detector"]
    SubAgents --> SA3["remediation_advisor"]

    Backend --> Logs["Log Files<br/>lambda_app.log<br/>lambda_errors.log<br/>lambda_payment.log"]
```

### What It Does

An AI-powered log analysis agent that reads AWS Lambda log files (currently local dummy files, swappable to real CloudWatch), identifies errors, detects anomalies, traces requests, and generates remediation playbooks — all with human approval before writing files.

### Why It Exists

Manual log analysis is slow and error-prone. This agent automates the full workflow: discovery → parsing → classification → pattern detection → root cause analysis → remediation — using the DeepAgents framework so each capability is modular, testable, and composable.

### How It Works

1. User sends a natural language query via CLI
2. The LLM (Ollama/Qwen, running locally) plans the work using `write_todos`
3. It uses custom tools to parse logs, extract errors, and generate stats
4. For complex analysis, it delegates to specialized subagents
5. Context management prevents the LLM from running out of context window
6. HITL requires user approval before writing any output files
7. Results are saved as Markdown reports

---

## Project Structure

```
deep_agentss/
│
├── run.py                         # CLI entry point — argument parsing, HITL loop
├── requirements.txt               # Dependencies (deepagents, langchain-ollama, etc.)
├── ARCHITECTURE.md                # This file
│
└── log_analyzer/                  # Main package
    ├── __init__.py                # Package marker
    ├── agent.py                   # Agent factory: create_log_analyzer_agent()
    ├── context_manager.py         # Custom ContextManagementMiddleware
    ├── AGENTS.md                  # Persistent memory (loaded by MemoryMiddleware)
    │
    ├── tools/                     # Custom @tool functions
    │   ├── __init__.py
    │   └── log_tools.py           # 4 tools: parse, extract, stats, time report
    │
    ├── backends/                  # Pluggable storage layer
    │   ├── __init__.py
    │   └── log_backend.py         # LocalLogBackend + AWSLambdaLogBackend stub
    │
    ├── skills/                    # On-demand workflow instructions (SkillsMiddleware)
    │   ├── identify-errors/
    │   │   └── SKILL.md           # "How to find and classify errors"
    │   ├── trace-request/
    │   │   └── SKILL.md           # "How to trace a requestId lifecycle"
    │   ├── anomaly-detection/
    │   │   └── SKILL.md           # "How to detect statistical anomalies"
    │   └── summarize-logs/
    │       └── SKILL.md           # "How to generate executive summaries"
    │
    ├── subagents/                 # Specialist subagent prompts (SubAgentMiddleware)
    │   ├── error_analyzer.md      # Root cause analysis specialist
    │   ├── pattern_detector.md    # Cross-file pattern/trend specialist
    │   └── remediation_advisor.md # Remediation playbook specialist
    │
    ├── dummy_logs/                # Generated test data
    │   ├── generate_logs.py       # Script to create realistic Lambda logs
    │   ├── lambda_app.log         # 600 requests, 24h, ~7% error rate (435 KB)
    │   ├── lambda_errors.log      # 200 requests, 2h, ~35% error rate (203 KB)
    │   └── lambda_payment.log     # 150 requests, 6h, ~2% error rate (97 KB)
    │
    └── context_history/           # Auto-created: offloaded context files
        └── context_*.md           # Saved conversation history (when context fills up)
```

---

## Data Flow

```
┌─────────────────────────────────────────────────────────────────────┐
│  User: "Find all errors and create a remediation playbook"         │
└─────────────────────────┬───────────────────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────────────────────┐
│  run.py                                                            │
│  1. Parse CLI args (--model, --source, --no-hitl, --stream)        │
│  2. Create MemorySaver checkpointer (for HITL state persistence)   │
│  3. Call create_log_analyzer_agent()                               │
│  4. agent.invoke() with the user's prompt                          │
│  5. HITL loop: detect interrupt → show preview → ask approval      │
└─────────────────────────┬───────────────────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────────────────────┐
│  agent.py → create_log_analyzer_agent()                            │
│  1. Resolve model: Ollama/Qwen (default) or cloud provider         │
│  2. Create backend: LocalLogBackend or AWSLambdaLogBackend         │
│  3. Register 5 custom tools (4 log tools + recall_context)         │
│  4. Load 4 skills from SKILL.md files                              │
│  5. Load AGENTS.md as persistent memory                            │
│  6. Build 3 subagent specs (each gets same model)                  │
│  7. Create ContextManagementMiddleware                             │
│  8. Call create_deep_agent() → returns CompiledStateGraph          │
└─────────────────────────┬───────────────────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────────────────────┐
│  DeepAgents Framework (create_deep_agent)                          │
│  Assembles the middleware stack automatically:                      │
│                                                                     │
│  ┌─ TodoListMiddleware ─────────────────────────────────────────┐   │
│  │  Adds write_todos/read_todos tools. Agent plans first.      │   │
│  ├─ MemoryMiddleware ───────────────────────────────────────────┤   │
│  │  Injects AGENTS.md content into system prompt at startup.   │   │
│  ├─ SkillsMiddleware ───────────────────────────────────────────┤   │
│  │  Makes SKILL.md files available on demand (agent requests).  │   │
│  ├─ FilesystemMiddleware ───────────────────────────────────────┤   │
│  │  Adds ls, glob, grep, read_file, write_file tools.          │   │
│  ├─ SubAgentMiddleware ─────────────────────────────────────────┤   │
│  │  Adds "task" tool for delegating to subagents.              │   │
│  ├─ SummarizationMiddleware ────────────────────────────────────┤   │
│  │  Auto-compresses context when >170k tokens. Keeps 6 msgs.  │   │
│  ├─ ContextManagementMiddleware (custom) ───────────────────────┤   │
│  │  Saves raw history to files. Provides recall_context tool.  │   │
│  ├─ PatchToolCallsMiddleware ───────────────────────────────────┤   │
│  │  Normalises edge cases in tool call formatting.             │   │
│  └─ HumanInTheLoopMiddleware ───────────────────────────────────┘   │
│     Pauses before write_file/edit_file for user approval.          │
│                                                                     │
│  Returns: CompiledStateGraph (a LangGraph graph)                   │
└─────────────────────────────────────────────────────────────────────┘
```

---

## Entry Point: run.py

**File:** [run.py](file:///c:/Users/RLE2094/Desktop/deep_agentss/run.py)

### What It Does
The CLI that users interact with. Takes a natural language prompt, builds the agent, runs it, and handles the HITL approval flow.

### How It Works

| Section | Lines | Purpose |
|---|---|---|
| `_check_dummy_logs()` | 44-61 | Checks if .log files exist; offers to generate them |
| `_handle_interrupt()` | 74-158 | **HITL loop**: detects pending `write_file`/`edit_file` tool calls, shows preview to user, asks Y/n/show, resumes agent |
| `_print_response()` | 161-179 | Extracts and prints the last AI message from the result |
| `_run_interactive()` | 182-221 | Runs agent.invoke() or agent.stream(), then checks for HITL interrupts in a loop |
| `main()` | 224-275 | Argument parsing, checkpointer creation, agent creation, execution |

### Why It Exists
Separates the CLI/UX concerns from the agent logic. The agent factory in `agent.py` returns a pure LangGraph graph — `run.py` handles everything about how that graph is invoked by a human.

### Key Design Decisions
- **MemorySaver checkpointer**: Required for HITL. Persists agent state across interrupt/resume so the agent can pause at `write_file`, show the user what it wants to write, and continue after approval.
- **HITL interrupt loop**: `while _handle_interrupt(agent, config): pass` — handles multiple consecutive writes in one session.
- **Streaming support**: `--stream` flag enables token-by-token output.

---

## Agent Factory: agent.py

**File:** [agent.py](file:///c:/Users/RLE2094/Desktop/deep_agentss/log_analyzer/agent.py)

### What It Does
Single factory function `create_log_analyzer_agent()` that assembles every component — backend, tools, skills, memory, subagents, middleware — into one `CompiledStateGraph`.

### Segment-by-Segment

| Lines | Section | What / Why |
|---|---|---|
| 1-27 | Module docstring | Usage examples: `agent.invoke()` and `agent.stream()` |
| 34-44 | Imports | DeepAgents core, backend, context manager, custom tools |
| 46-63 | **Constants** | `DEFAULT_OLLAMA_MODEL = "ollama:qwen3-coder:480b-cloud"` — the model ALL agents use |
| 70-97 | **System prompt** | Injected into every LLM call. Defines the core workflow: `write_todos` → `glob` → `grep` → parse → delegate → `write_file`. Context management rules. Output standards. |
| 104-115 | `_load_subagent_prompt()` | Reads `.md` files from `subagents/`, strips YAML frontmatter |
| 118-164 | `_load_subagents()` | Builds 3 `SubAgent` TypedDicts, each with: name, description, system_prompt, tools, skills, model |
| 171-215 | `create_log_analyzer_agent()` | **Main factory**. Takes source (local/aws), model, HITL flag. Returns `CompiledStateGraph`. |
| 225-230 | Step 1: Backend | `get_log_backend()` — local filesystem or AWS stub |
| 235-240 | Step 2: Custom tools | 4 log analysis tools + recall_context (added later) |
| 246-251 | Step 3: Skills | 4 skill directory paths |
| 256 | Step 4: Memory | `["/AGENTS.md"]` — persistent guidelines |
| 262 | Step 5: Subagents | 3 specialists, each gets the same Ollama model |
| 267 | Step 6: HITL | `interrupt_on = {"write_file": True, "edit_file": True}` |
| 276-283 | Step 7: Context mgr | Custom middleware + append `recall_context` tool |
| 309-321 | Step 8: Assembly | `create_deep_agent()` call with all components |

### Why It Exists
**Single point of configuration.** Change one parameter (e.g., `source="aws"`) and everything adapts. No need to touch individual middleware or rewire the graph.

---

## Middleware Pipeline

The middleware stack runs **in order** on every agent loop iteration:

```
User Message → TodoList → Memory → Skills → Filesystem → SubAgents →
Summarization → ContextManagement → PatchToolCalls → HITL → LLM → Response
```

### Each Middleware Explained

| # | Middleware | What It Does | Why It's Needed |
|---|---|---|---|
| 1 | **TodoListMiddleware** | Adds `write_todos` and `read_todos` tools. Agent always plans before executing. | Forces structured task decomposition instead of ad-hoc tool calling |
| 2 | **MemoryMiddleware** | Loads `AGENTS.md` content into the system prompt at startup | Persistent guidelines (log formats, priorities, safety rules) available every session |
| 3 | **SkillsMiddleware** | Makes 4 SKILL.md files available. Agent can request specific skills on demand. | Keeps system prompt lean; skills only loaded when relevant |
| 4 | **FilesystemMiddleware** | Adds `ls`, `glob`, `grep`, `read_file`, `write_file`, `edit_file` tools | All file operations the agent needs — reading logs, writing reports |
| 5 | **SubAgentMiddleware** | Adds `task` tool. Main agent delegates to error_analyzer, pattern_detector, remediation_advisor. | Isolated context per specialist prevents cross-contamination; each subagent focuses on one thing |
| 6 | **SummarizationMiddleware** | When context > 170k tokens, compresses old messages into a summary. Keeps last 6 messages. | Prevents context window overflow. Logs can generate hundreds of KB of tool output. |
| 7 | **ContextManagementMiddleware** | Before summarization compresses, saves full raw history to `.md` files in `context_history/`. Provides `recall_context` tool. | Raw data is never lost. Agent can retrieve old context if needed. Visible logging. |
| 8 | **PatchToolCallsMiddleware** | Normalises edge cases in tool call formatting | Some models produce malformed tool calls; this fixes them |
| 9 | **HumanInTheLoopMiddleware** | Pauses execution before `write_file` / `edit_file`. Requires user approval via `run.py`. | Safety gate — prevents the agent from writing incorrect remediation scripts without review |

---

## Custom Tools: tools/log_tools.py

**File:** [log_tools.py](file:///c:/Users/RLE2094/Desktop/deep_agentss/log_analyzer/tools/log_tools.py)

Four `@tool` functions the agent can call:

### Tool 1: `parse_lambda_log_entry(raw_line: str) → dict`

**What:** Parses a single log line into structured fields.
**How:** Regex matching against 5 formats:
- JSON structured (`{...}`)
- REPORT line (`REPORT RequestId: ...`)
- START line (`START RequestId: ...`)
- END line (`END RequestId: ...`)
- Plain tab-separated (`<timestamp>\t<requestId>\t<LEVEL>\t<message>`)

**Why:** The LLM can't reliably parse complex log formats. This tool gives it clean structured data.

### Tool 2: `extract_errors_from_file(file_path: str) → list[dict]`

**What:** Reads a log file line-by-line, extracts all ERROR/CRITICAL/WARN entries.
**How:** Fast keyword scan first (`ERROR`, `CRITICAL`, `WARN`, `Exception`, `Traceback`), then full parsing only on matching lines.
**Why:** Efficient bulk extraction. Avoids loading entire files into context.

### Tool 3: `summarize_error_stats(log_dir: str) → dict`

**What:** Aggregates statistics across ALL `.log` files in a directory.
**Returns:** `{total_lines, total_requests, error_count, warning_count, error_rate_pct, error_types: {name: count}, per_file: [...]}`
**Why:** Gives the agent a bird's-eye view of the entire log directory before drilling down.

### Tool 4: `generate_time_report(log_dir: str, hours: int = 6) → str`

**What:** Creates an hourly-bucketed error frequency Markdown table.
**Returns:** A formatted table: `| Hour (UTC) | Errors | Warnings | Total Lines | Error Rate |`
**Why:** Anomaly detection needs time-series data. The agent can spot spikes visually.

### Tool 5: `recall_context(session_id: str = "latest") → str`

**What:** Retrieves previously offloaded conversation history from `context_history/` files.
**Why:** When SummarizationMiddleware compresses old context, the agent can still access the raw data.

---

## Pluggable Backends: backends/log_backend.py

**File:** [log_backend.py](file:///c:/Users/RLE2094/Desktop/deep_agentss/log_analyzer/backends/log_backend.py)

### Architecture

```
          get_log_backend("local")          get_log_backend("aws")
                  │                                  │
                  ▼                                  ▼
        ┌─────────────────┐              ┌──────────────────────┐
        │ LocalLogBackend │              │ AWSLambdaLogBackend  │
        │ (extends        │              │ (stub — implements   │
        │  FilesystemBackend)│            │  BackendProtocol)    │
        └────────┬────────┘              └──────────┬───────────┘
                 │                                  │
                 ▼                                  ▼
        Local .log files                 CloudWatch Logs API
        (dummy_logs/)                    (boto3, commented out)
```

### LocalLogBackend (active)

**What:** Extends `FilesystemBackend` from DeepAgents. Provides `read_file`, `write_file`, `ls`, `glob`, `grep` — all operating on local filesystem.
**Why:** For development and testing with dummy logs. The agent's file tools all route through this backend.

### AWSLambdaLogBackend (stub)

**What:** Placeholder class with every `BackendProtocol` method stubbed out. Each method has a docstring showing the **exact boto3 API call** you'd use.
**Why:** When you have AWS access, implement these methods and change `source="aws"` — everything else stays the same.

### get_log_backend() factory

**What:** Returns `LocalLogBackend` or `AWSLambdaLogBackend` based on the `source` parameter.
**Why:** One-line backend swap. The agent code never knows which backend it's using.

---

## Context Management: context_manager.py

**File:** [context_manager.py](file:///c:/Users/RLE2094/Desktop/deep_agentss/log_analyzer/context_manager.py)

### The Problem
Log analysis generates massive tool outputs (extracting errors from 435 KB log files). The LLM's context window fills up fast.

### Two-Layer Solution

| Layer | Component | When | What Happens |
|---|---|---|---|
| Layer 1 | **ContextManagementMiddleware** (custom) | Before every LLM call | Monitors msg/token count. If >30 msgs or >100k tokens, saves full raw history to `context_history/context_*.md` |
| Layer 2 | **SummarizationMiddleware** (built-in) | When >170k tokens | Compresses old messages into a summary. Keeps last 6 messages. |

### How It Works

```
Before every LLM call:
  → ContextManagementMiddleware.before_model()
      Check: 17 messages, ~22k tokens → "OK" (below threshold)
      Check: 35 messages, ~120k tokens → "OFFLOADING"
        → Save to context_history/context_20260303T131200Z_001.md
        → Print: [CONTEXT] >> OFFLOADED 35 messages to file
  → SummarizationMiddleware.before_model()
      If tokens > 170k → summarize old messages, keep last 6
  → LLM call (always has room for new context)

After every LLM call:
  → ContextManagementMiddleware.after_model()
      Print: [CONTEXT] POST-RESPONSE | Messages: 8 | Tokens: ~15,000
```

### Terminal Output (what you see)
```
[CONTEXT] OK | Messages: 12/30 | Tokens: ~45,000/100,000 | Offloads: 0
[CONTEXT] POST-RESPONSE | Messages: 14 | Tokens: ~46,200

[CONTEXT] OFFLOADING | Messages: 35/30 | Tokens: ~120,000/100,000 | Offloads: 1
[CONTEXT] >> OFFLOADED 35 messages (~120,000 tokens) to: context_20260303T131200Z_001.md (48 KB)
[CONTEXT] >> Agent can recall this with: recall_context()
```

---

## Persistent Memory: AGENTS.md

**File:** [AGENTS.md](file:///c:/Users/RLE2094/Desktop/deep_agentss/log_analyzer/AGENTS.md)

### What It Does
Injected into the system prompt at startup via `MemoryMiddleware`. Contains:

| Section | Content |
|---|---|
| AWS Lambda Log Format | Exact log line structures (plain, JSON, REPORT) |
| Key Fields to Extract | `requestId`, `timestamp`, `level`, `errorType`, `duration_ms`, etc. |
| Analysis Priorities | CRITICAL > ERROR > WARN > INFO > DEBUG |
| Standard Workflow | write_todos → ls → grep → delegate → write_file |
| Output Format | Every report must have: Summary, Error Table, Trends, Recommendations |
| Safety Rules | Never delete logs, confirm remediation, flag >50% error rate as CRITICAL |

### Why It Exists
The LLM doesn't inherently know Lambda log formats. This file teaches it — and since it's loaded via `MemoryMiddleware`, it persists across all conversations without bloating the system prompt definition in code.

---

## Skills

Four on-demand workflow instructions loaded by `SkillsMiddleware`. The agent requests them when relevant — they aren't always in context.

### identify-errors/SKILL.md
**When used:** "Find all errors" / "What's failing?"
**Workflow:** glob → grep for ERROR/WARN → extract_errors_from_file → classify by errorType → generate report

### trace-request/SKILL.md
**When used:** "Trace request abc-123"
**Workflow:** grep for requestId across ALL files → parse each line → reconstruct full lifecycle (START → INFO → ERROR → REPORT)

### anomaly-detection/SKILL.md
**When used:** "Are there anomalies in the last 6 hours?"
**Workflow:** generate_time_report → identify spikes (>10% error rate) → delegate to pattern_detector → report

### summarize-logs/SKILL.md
**When used:** "Generate an executive summary"
**Workflow:** summarize_error_stats → generate_time_report → extract top errors → write comprehensive Markdown report

### Why Skills Instead of Hardcoded Prompts?
Skills are **loaded on demand**. If the user asks "trace request X", only the trace-request skill is injected — the other 3 don't waste context window space.

---

## Subagents

Three specialist subagents with **isolated context windows**. The main agent delegates to them using the `task` tool.

### error_analyzer

**File:** [error_analyzer.md](file:///c:/Users/RLE2094/Desktop/deep_agentss/log_analyzer/subagents/error_analyzer.md)
**Purpose:** Deep root cause analysis of specific errors
**Own Tools:** `parse_lambda_log_entry`, `extract_errors_from_file`
**Own Skills:** identify-errors
**Speciality:** Classifies errors by type (TimeoutError, ConnectionError, MemoryError, etc.), determines if transient or persistent, produces structured error reports.

### pattern_detector

**File:** [pattern_detector.md](file:///c:/Users/RLE2094/Desktop/deep_agentss/log_analyzer/subagents/pattern_detector.md)
**Purpose:** Cross-file trend and pattern analysis
**Own Tools:** `summarize_error_stats`, `generate_time_report`
**Own Skills:** anomaly-detection
**Speciality:** Finding error cascades (Service A timeout → Service B failure), time-based anomalies, correlated patterns.

### remediation_advisor

**File:** [remediation_advisor.md](file:///c:/Users/RLE2094/Desktop/deep_agentss/log_analyzer/subagents/remediation_advisor.md)
**Purpose:** Actionable fix plans and operational runbooks
**Own Tools:** `parse_lambda_log_entry`
**Own Skills:** summarize-logs
**Speciality:** Produces step-by-step remediation playbooks. **Requires HITL approval** before writing any files.

### Why Subagents Instead of One Big Agent?
- **Isolation:** Each subagent has its own context window — error analysis doesn't pollute pattern detection.
- **Specialisation:** Each gets only the tools it needs.
- **Composability:** The main agent orchestrates: "First error_analyzer finds issues, then pattern_detector finds trends, then remediation_advisor writes fixes."

---

## Dummy Logs

**Directory:** `log_analyzer/dummy_logs/`
**Generator:** [generate_logs.py](file:///c:/Users/RLE2094/Desktop/deep_agentss/log_analyzer/dummy_logs/generate_logs.py)

### Generated Files

| File | Requests | Error Rate | Time Span | Purpose |
|---|---|---|---|---|
| `lambda_app.log` | 600 | ~7% | Last 24 hours | Normal traffic with occasional errors |
| `lambda_errors.log` | 200 | ~35% | Last 2 hours | **Incident window** — simulates an outage |
| `lambda_payment.log` | 150 | ~2% | Last 6 hours | Healthy service, minimal errors |

### Error Types Seeded

8 realistic error scenarios with full stack traces:
`TimeoutError`, `ConnectionError`, `JSONDecodeError`, `KeyError`, `PermissionError`, `MemoryError`, `ValidationError`, `ImportError`

### Log Formats Generated
Each request produces: START line → INFO/DEBUG lines → (optional) JSON error + stack trace → END line → REPORT line. Cold starts are included at ~4-15% rate.

---

## Human-in-the-Loop (HITL)

### Flow

```
Agent decides to call write_file("remediation_playbook.md", content)
                          │
                          ▼
         HumanInTheLoopMiddleware intercepts
                          │
                          ▼
              Agent state saved to MemorySaver checkpointer
                          │
                          ▼
         run.py _handle_interrupt() detects pending tool call
                          │
                          ▼
    ┌─────────────────────────────────────────────┐
    │ [HITL] Agent wants to perform:              │
    │   Tool: write_file                          │
    │   File: remediation_playbook.md             │
    │   Preview: # Remediation Playbook...        │
    │                                             │
    │   Approve this action? [Y/n/show]           │
    └─────────────────────────────────────────────┘
                          │
              ┌───────────┴───────────┐
              │                       │
         User: "Y"               User: "n"
              │                       │
              ▼                       ▼
    agent.invoke(resume=True)    Agent stops,
    → write_file executes        file not written
    → Agent continues
```

### Why HITL?
The remediation_advisor subagent generates fix scripts and playbooks. Without HITL, a hallucinated remediation could damage production systems. The `show` option lets you review the **full file content** before approving.

---

## How to Switch to AWS

### Step 1: Implement the stub (one file)

In `backends/log_backend.py`, each method of `AWSLambdaLogBackend` has the **exact boto3 call** commented in the docstring. Uncomment and adapt.

### Step 2: Change one parameter

```python
# Before (local dummy logs)
agent = create_log_analyzer_agent(source="local")

# After (real AWS CloudWatch)
agent = create_log_analyzer_agent(
    source="aws",
    log_group="/aws/lambda/order-processor",
    region="us-east-1",
)
```

### Step 3: Nothing else changes

The agent code, tools, skills, subagents, middleware — all identical. Only the backend (how files are read/written) changes.

---

## DeepAgents vs Raw LangGraph

This codebase uses **DeepAgents**, which is built ON TOP of LangGraph. Here's why:

| Feature | With DeepAgents | Building from scratch with LangGraph |
|---|---|---|
| `create_deep_agent()` | Single function call, returns `CompiledStateGraph` | Manual: define state schema, nodes, edges, compile graph |
| File operations (ls, grep, read, write) | `FilesystemMiddleware` — automatic | Build 6+ tools yourself |
| Planning (write_todos) | `TodoListMiddleware` — automatic | Build todo system yourself |
| Persistent memory (AGENTS.md) | `MemoryMiddleware` — one line | Manual prompt injection |
| On-demand skills (SKILL.md) | `SkillsMiddleware` — automatic | Not available — manual context switching |
| Subagent delegation | `SubAgentMiddleware` — `task` tool | Manual sub-graph wiring, state passing, context isolation |
| Context compression | `SummarizationMiddleware` — automatic | Build summarizer yourself (~200 lines) |
| HITL approval gates | `HumanInTheLoopMiddleware` — one dict | Manual interrupt/resume setup with checkpointer |
| Context offloading | Custom middleware plugs in via `middleware=[...]` param | Build entire middleware system yourself |
| LangGraph features | Full access (it IS a LangGraph graph) | Full access |

**Bottom line:** DeepAgents gives ~2000 lines of production-ready infrastructure for free. This project's custom code is focused entirely on log analysis, not framework plumbing.
