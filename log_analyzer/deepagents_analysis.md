# DeepAgents: End-to-End Analysis
> **Source:** [GitHub @ 54d7a5d](https://github.com/langchain-ai/deepagents/tree/54d7a5db286b43f5fe9700e03f54dfbadc21e920) · [CodeWiki](https://codewiki.google/github.com/langchain-ai/deepagents)

---

## 1. What Is DeepAgents?

**DeepAgents** is an open-source (MIT), *batteries-included* agent harness built on top of **LangChain** and **LangGraph**. It gives you a fully working, autonomous AI agent out of the box — with planning, filesystem access, shell execution, subagent delegation, and smart context management — all wired up and production-ready. You customize only what you need.

> [!IMPORTANT]
> The agent returned by `create_deep_agent()` is a native **compiled LangGraph graph** (`CompiledStateGraph`), meaning you get all LangGraph features for free: streaming, Studio, checkpointers, persistence, and HITL (human-in-the-loop).

---

## 2. Monorepo Structure

```
deepagents/
├── libs/
│   ├── deepagents/          # Core Python SDK  (pip install deepagents)
│   ├── cli/                 # Terminal CLI       (uv tool install deepagents-cli deepagents)
│   ├── acp/                 # Agent Context Protocol support
│   ├── harbor/              # Evaluation / benchmark framework
│   └── partners/
│       └── daytona/         # Daytona sandbox partner integration
├── examples/
│   ├── content-builder-agent/
│   ├── deep_research/
│   ├── text-to-sql-agent/
│   ├── ralph_mode/
│   └── downloading_agents/
├── AGENTS.md                # Global dev guidelines for AI coding agents
└── README.md
```

Each package under `libs/` has its own **`pyproject.toml`** and **`uv.lock`** — independently versioned and installable.

---

## 3. Core SDK — `libs/deepagents/`

### 3.1 Public API (`__init__.py`)

```python
from deepagents import (
    create_deep_agent,        # Main factory function
    FilesystemMiddleware,     # File tool middleware
    MemoryMiddleware,         # AGENTS.md memory injection
    SubAgent,                 # Subagent type dict
    SubAgentMiddleware,       # Subagent orchestration middleware
    CompiledSubAgent,         # Pre-compiled graph subagent
)
```

### 3.2 `create_deep_agent()` — The Entry Point ([graph.py](https://github.com/langchain-ai/deepagents/blob/54d7a5db286b43f5fe9700e03f54dfbadc21e920/libs/deepagents/deepagents/graph.py))

This is the single top-level factory. Its full signature:

```python
def create_deep_agent(
    model: str | BaseChatModel | None = None,    # Default: claude-sonnet-4-5
    tools: Sequence[...] | None = None,
    *,
    system_prompt: str | SystemMessage | None = None,
    middleware: Sequence[AgentMiddleware] = (),
    subagents: list[SubAgent | CompiledSubAgent] | None = None,
    skills: list[str] | None = None,
    memory: list[str] | None = None,
    response_format: ResponseFormat | None = None,
    context_schema: type[Any] | None = None,
    checkpointer: Checkpointer | None = None,
    store: BaseStore | None = None,
    backend: BackendProtocol | BackendFactory | None = None,
    interrupt_on: dict[str, bool | InterruptOnConfig] | None = None,
    debug: bool = False,
    name: str | None = None,
    cache: BaseCache | None = None,
) -> CompiledStateGraph
```

**What it does internally:**
1. Resolves the model (defaults to Claude Sonnet 4.5, 20K max tokens)
2. Computes per-model summarization defaults
3. Sets up the **general-purpose subagent** (with its own middleware stack)
4. Processes any user-provided custom subagents
5. Builds the **main agent middleware stack** (see §4)
6. Combines system prompt with `BASE_AGENT_PROMPT`
7. Calls `langchain.agents.create_agent(...)` and sets `recursion_limit=1000`

---

## 4. Middleware Pipeline

Middleware is the heart of DeepAgents — it wraps the agent loop to inject tools, context, and behaviour. The stack is built in this order:

```
Main Agent Middleware Stack:
┌─────────────────────────────────┐
│ 1. TodoListMiddleware            │  write_todos / read_todos planning tools
│ 2. MemoryMiddleware (optional)   │  Injects AGENTS.md files into system prompt
│ 3. SkillsMiddleware (optional)   │  Loads SKILL.md context from skill folders
│ 4. FilesystemMiddleware          │  read_file, write_file, edit_file, ls, glob, grep
│ 5. SubAgentMiddleware            │  Provides `task` tool to delegate to subagents
│ 6. SummarizationMiddleware       │  Auto-summarizes when context gets too long
│ 7. AnthropicPromptCachingMiddleware │ Prompt caching (ignored if not Anthropic)
│ 8. PatchToolCallsMiddleware      │  Normalizes tool call formats
│ [user-provided middleware]       │  Appended after standard stack
│ HumanInTheLoopMiddleware (opt)  │  Pauses for approval on specified tools
└─────────────────────────────────┘
```

### Key Middleware Components

| Middleware | File | Purpose |
|---|---|---|
| `TodoListMiddleware` | langchain stdlib | `write_todos`/`read_todos` for task planning |
| `FilesystemMiddleware` | `middleware/filesystem.py` | File operations tools via backend |
| `SubAgentMiddleware` | `middleware/subagents.py` | `task` tool → spawns subagents with isolated context |
| `SummarizationMiddleware` | `middleware/summarization.py` | Auto-summarizes old messages; persists full history to backend |
| `MemoryMiddleware` | `middleware/memory.py` | Loads `AGENTS.md` files into system prompt |
| `SkillsMiddleware` | `middleware/skills.py` | Loads `SKILL.md` context files into prompts |
| `PatchToolCallsMiddleware` | `middleware/patch_tool_calls.py` | Normalizes tool call edge cases |
| `AnthropicPromptCachingMiddleware` | langchain_anthropic | Cache-breaks for Anthropic models |
| `HumanInTheLoopMiddleware` | langchain stdlib | Pause + interrupt on specified tool calls |

---

## 5. Backend System

The **backend** is a pluggable interface for file storage and shell execution. It decouples the agent from where files and state live.

### Backend Protocol (`backends/protocol.py`)

Defines `BackendProtocol` — the interface all backends implement — including `SandboxBackendProtocol` for shell execution support.

### Available Backends

| Backend | Class | Description |
|---|---|---|
| **StateBackend** | `backends/state.py` | Stores files in LangGraph state (in-memory, default) |
| **FilesystemBackend** | `backends/filesystem.py` | Reads/writes real files on disk |
| **LocalShellBackend** | `backends/local_shell.py` | Adds local shell execution (`execute` tool) |
| **StoreBackend** | `backends/store.py` | Persists files to LangGraph `BaseStore` (cross-session) |
| **SandboxBackend** | `backends/sandbox.py` | Remote sandbox execution (Modal/Runloop/Daytona) |
| **CompositeBackend** | `backends/composite.py` | Composes multiple backends (e.g., FS + shell + store) |

> [!NOTE]
> By default, `create_deep_agent()` uses `StateBackend` — files live in the graph state and are ephemeral per run. The `execute` tool is unavailable without a sandbox-capable backend.

---

## 6. Subagent System (`middleware/subagents.py`)

DeepAgents supports a **hierarchical multi-agent** pattern where the main agent can delegate tasks to **subagents** with isolated context windows.

### Types
- **`SubAgent`** — A TypedDict spec: `name`, `description`, `prompt`, optional `tools`, `model`, `middleware`, `skills`
- **`CompiledSubAgent`** — A pre-built `runnable` (any LangGraph graph) you bring in directly
- **`GENERAL_PURPOSE_SUBAGENT`** — Built-in subagent always present; handles delegation when no specialized subagent matches

### How it works
The `SubAgentMiddleware` injects a **`task`** tool into the main agent. When called, it:
1. Selects the best subagent based on the task description
2. Creates a new agent run with a **fresh context window**
3. Returns results to the parent agent

Each subagent has the **same base middleware stack** (TodoList + Filesystem + Summarization + etc.) plus its own skills/tools.

---

## 7. Skills & Memory

### Skills (`SKILL.md` pattern)
Skills are **structured knowledge folders** that teach the agent domain-specific workflows. Each skill folder contains a `SKILL.md` file with YAML frontmatter (name, description) and markdown instructions. The `SkillsMiddleware` loads matching skills into the agent's context.

**Example skill types found in the repo:**
- `arxiv-search` — How to search academic papers
- `web-research` — Web search workflow
- `blog-post` — Content writing instructions
- `social-media` — Social media post creation
- `query-writing` — SQL query patterns
- `schema-exploration` — DB schema navigation
- `skill-creator` — A meta-skill for creating new skills

### Memory (`AGENTS.md` files)
The `MemoryMiddleware` loads **`AGENTS.md`** files into the system prompt at agent startup. These files contain persistent project context, conventions, or any background information the agent should always have available.

---

## 8. CLI — `libs/cli/deepagents_cli/`

The **Deep Agents CLI** is a rich terminal application (built with **Textual**) that extends the SDK with interactive and production features.

```bash
uv tool install deepagents-cli deepagents
deepagents  # start interactive session
```

### CLI-exclusive Features

| Feature | File | Description |
|---|---|---|
| **Conversation resume** | `sessions.py` | Persist and resume sessions across runs |
| **Web search** | built-in skill | Internet access skill |
| **Remote sandboxes** | `integrations/` | Modal, Runloop, Daytona for isolated execution |
| **Persistent memory** | `local_context.py` | Cross-session memory |
| **Custom skills** | `skills/` | Load user-defined skill folders |
| **HITL approval** | `widgets/approval.py` | UI widget for human approval of tool calls |
| **LangSmith tracing** | `integrations/langsmith.py` | Built-in observability |

### CLI Architecture

```
deepagents_cli/
├── main.py            # CLI entry point, arg parsing
├── app.py             # Textual TUI application (61KB - the main UI)
├── agent.py           # Agent creation for CLI context
├── backends.py        # CLI backend configuration
├── config.py          # Settings management (43KB)
├── sessions.py        # Conversation persistence
├── local_context.py   # Local memory management
├── non_interactive.py # Non-interactive/batch mode
├── skills/            # Skill loading logic
│   ├── commands.py    # /slash commands
│   └── load.py        # SKILL.md loading
├── subagents.py       # Subagent spec handling
├── integrations/
│   ├── modal.py       # Modal sandbox
│   ├── runloop.py     # Runloop sandbox
│   ├── daytona.py     # Daytona sandbox
│   ├── sandbox_factory.py  # Sandbox selection
│   └── langsmith.py   # Tracing
└── widgets/           # Textual UI components
    ├── messages.py    # Chat message rendering (42KB)
    ├── chat_input.py  # Input box with multiline (24KB)
    ├── approval.py    # HITL approval dialog
    ├── autocomplete.py # Command autocomplete
    ├── diff.py        # File diff display
    └── ...
```

---

## 9. Additional Libraries

### `libs/acp/` — Agent Context Protocol
Implements ACP support (`deepagents_acp`). Provides an alternative agent runner interface compatible with the ACP standard for interoperability between different AI agent frameworks.

### `libs/harbor/` — Evaluation Framework
A benchmarking/evaluation harness (`deepagents_harbor`). Contains:
- `backend.py` — Harbor evaluation backend
- `deepagents_wrapper.py` — Wraps Deep Agents for evaluation runs
- `scripts/analyze.py` — Analysis scripts (29KB)
- `scripts/harbor_langsmith.py` — LangSmith integration for tracing evals

### `libs/partners/daytona/` — Partner Integration
Provides `langchain_daytona` with `DaytonaSandbox` — a remote sandbox backend using [Daytona](https://daytona.io) for isolated code execution.

---

## 10. Examples

| Example | Description |
|---|---|
| `deep_research/` | Multi-step research agent with web search tools + Jupyter notebook demo |
| `content-builder-agent/` | Content creation with blog-post and social-media skills + subagents.yaml |
| `text-to-sql-agent/` | Natural language → SQL with schema-exploration and query-writing skills |
| `ralph_mode/` | Custom "Ralph mode" personality example |
| `downloading_agents/` | How to download and run pre-built agent ZIPs |

---

## 11. Architecture Diagram

```mermaid
graph TD
    U["User / Application"] -->|invoke / stream| DA["create_deep_agent()\nCompiledStateGraph"]
    DA --> MW["Middleware Stack"]
    MW --> M1["TodoListMiddleware\n(write_todos, read_todos)"]
    MW --> M2["MemoryMiddleware\n(AGENTS.md → system prompt)"]
    MW --> M3["SkillsMiddleware\n(SKILL.md → context)"]
    MW --> M4["FilesystemMiddleware\n(ls, read, write, edit, glob, grep)"]
    MW --> M5["SubAgentMiddleware\n(task tool)"]
    MW --> M6["SummarizationMiddleware\n(auto context compression)"]
    MW --> M7["HumanInTheLoopMiddleware\n(optional interrupt_on)"]
    M5 -->|delegates| SA["Subagents\n(isolated context)"]
    SA --> GP["General-Purpose Subagent\n(always available)"]
    SA --> CS["Custom Subagents\n(user-defined)"]
    M4 --> B["Backend Layer"]
    B --> SB["StateBackend\n(in-memory, default)"]
    B --> FB["FilesystemBackend\n(local disk)"]
    B --> LSB["LocalShellBackend\n(shell execution)"]
    B --> STB["StoreBackend\n(LangGraph Store)"]
    B --> SBX["SandboxBackend\n(Modal/Runloop/Daytona)"]
    B --> CB["CompositeBackend\n(combine multiple)"]
    DA --> LG["LangGraph Runtime\nStreaming · Checkpoints · Studio"]
```

---

## 12. Quickstart Reference

### Minimal
```python
from deepagents import create_deep_agent

agent = create_deep_agent()
result = agent.invoke({"messages": [{"role": "user", "content": "Research LangGraph and write a summary"}]})
```

### Customized
```python
from langchain.chat_models import init_chat_model
from deepagents import create_deep_agent

agent = create_deep_agent(
    model=init_chat_model("openai:gpt-4o"),
    tools=[my_custom_tool],
    system_prompt="You are a research assistant.",
    skills=["/skills/web-research/"],
    memory=["/memory/AGENTS.md"],
    interrupt_on={"edit_file": True},   # HITL approval before file edits
    checkpointer=my_checkpointer,       # persist state
)
```

### With Local Shell
```python
from deepagents import create_deep_agent
from deepagents.backends import LocalShellBackend

agent = create_deep_agent(
    backend=lambda rt: LocalShellBackend(rt, root_dir="/my/project")
)
```

### CLI
```bash
export ANTHROPIC_API_KEY=...
uv tool install deepagents-cli deepagents
deepagents                        # Interactive TUI
deepagents --no-interactive       # Batch/CI mode
```

---

## 13. Development Guidelines (from `AGENTS.md`)

| Area | Guideline |
|---|---|
| **Package manager** | `uv` (not pip/poetry). Each lib has its own `uv.lock` |
| **Linting** | `ruff` — inline `# noqa: RULE` over file-level suppressions |
| **Type checking** | `ty` — all code must have full type hints |
| **Testing** | `pytest` — unit tests in `tests/unit_tests/` (no network), integration in `tests/integration_tests/` |
| **Public API** | Never break function signatures without warning. Use keyword-only args for new params |
| **Docstrings** | Google-style, types in signatures not docstrings |
| **Commit titles** | Conventional Commits: `feat(sdk): ...`, `fix(cli): ...` — all lowercase |
| **PR notes** | Mention AI agent involvement. Describe "why", not "what" |
| **Security** | No `eval()`/`exec()` on user input. Proper exception handling. No bare `except:` |

---

## 14. Key Takeaways

1. **`create_deep_agent()` is the only thing you need to call** — everything else is optional customization
2. **Provider-agnostic** — works with Claude, GPT, Gemini, Groq, or any LangChain-compatible model via `init_chat_model("provider:model")`
3. **Middleware-first design** — every capability (planning, FS, subagents, summarization) is a composable middleware layer
4. **Backend abstraction** — swapping where files live (memory → disk → remote sandbox) requires only changing the `backend=` parameter
5. **MCP support** — via `langchain-mcp-adapters`, any MCP server becomes a tool source
6. **Production-ready** — LangGraph gives checkpointing, streaming, Studio UI, and `recursion_limit=1000` out of the box
7. **JS/TS version** — [deepagents.js](https://github.com/langchain-ai/deepagentsjs) is the TypeScript counterpart
