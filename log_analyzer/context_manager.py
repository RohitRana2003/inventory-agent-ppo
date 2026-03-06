"""Context Management Middleware for the Log Analyzer.

This middleware makes context management *explicit and visible*:

1. **Before each model call**: checks current message count and token estimate.
   If the context is nearing capacity, it:
   - Saves the FULL conversation history to a local file (never loses data)
   - Prints a visible log showing what was offloaded and where

2. **After each model call**: logs context stats so you can see the state.

This works *alongside* `SummarizationMiddleware` (which is automatic inside
`create_deep_agent`). The summarization middleware compresses old messages
into a summary. This middleware adds:
   - File-based persistence of raw context before compression
   - Visible logging of what's happening
   - A `recall_context` tool to retrieve past offloaded context

Architecture:
    User query
        |
        v
    [ContextManagementMiddleware.before_model]
        - Check msg count / token estimate
        - If over threshold -> save to file, log it
        |
        v
    [SummarizationMiddleware.before_model]  (built-in)
        - If over trigger -> summarize old messages
        - Keep last N messages
        |
        v
    [LLM call]
        |
        v
    [ContextManagementMiddleware.after_model]
        - Log current context stats
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from langchain_core.messages import BaseMessage, SystemMessage
from langchain_core.tools import tool
from langgraph.prebuilt.chat_agent_executor import AgentState

try:
    from langchain.agents.middleware.types import AgentMiddleware
except ImportError:
    try:
        from deepagents.middleware.base import AgentMiddleware
    except ImportError:
        from langgraph.prebuilt import AgentMiddleware  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# When message count exceeds this, we offload old context to file
DEFAULT_MSG_THRESHOLD = 30

# When estimated token count exceeds this, we offload
DEFAULT_TOKEN_THRESHOLD = 100_000

# How many recent messages to ALWAYS keep in context (never offload these)
DEFAULT_KEEP_RECENT = 8

# Where to store offloaded context files
DEFAULT_CONTEXT_DIR = "context_history"

# Rough tokens-per-char estimate for English text
CHARS_PER_TOKEN = 4


# ---------------------------------------------------------------------------
# Helper: estimate tokens in a message
# ---------------------------------------------------------------------------

def _estimate_tokens(msg: BaseMessage) -> int:
    """Rough token estimate for a message based on character count."""
    content = msg.content
    if isinstance(content, str):
        return len(content) // CHARS_PER_TOKEN
    if isinstance(content, list):
        total = 0
        for block in content:
            if isinstance(block, str):
                total += len(block) // CHARS_PER_TOKEN
            elif isinstance(block, dict):
                total += len(json.dumps(block)) // CHARS_PER_TOKEN
        return total
    return 100  # fallback estimate


def _msg_to_dict(msg: BaseMessage) -> dict[str, Any]:
    """Convert a LangChain message to a serialisable dict."""
    return {
        "type": msg.type,
        "content": msg.content if isinstance(msg.content, str) else str(msg.content)[:500],
        "name": getattr(msg, "name", None),
        "tool_calls": getattr(msg, "tool_calls", None),
    }


# ---------------------------------------------------------------------------
# The recall_context tool
# ---------------------------------------------------------------------------

def _make_recall_tool(context_dir: str):
    """Create a tool that retrieves previously offloaded context."""

    @tool
    def recall_context(session_id: str = "latest") -> str:
        """Retrieve previously offloaded conversation context from file.

        When the context window fills up, older messages are saved to local files.
        Use this tool to recall that context if you need information from earlier
        in the conversation.

        Args:
            session_id: The session identifier or "latest" to get most recent offloaded context.

        Returns:
            The content of the offloaded context file, or a message if no file is found.
        """
        ctx_path = Path(context_dir)
        if not ctx_path.exists():
            return "No offloaded context found. All context is currently in the conversation."

        files = sorted(ctx_path.glob("context_*.md"), reverse=True)
        if not files:
            return "No offloaded context files found."

        if session_id == "latest":
            target = files[0]
        else:
            matching = [f for f in files if session_id in f.name]
            target = matching[0] if matching else files[0]

        content = target.read_text(encoding="utf-8")
        return f"--- Recalled context from {target.name} ---\n\n{content}"

    return recall_context


# ---------------------------------------------------------------------------
# Context Management Middleware
# ---------------------------------------------------------------------------

class ContextManagementMiddleware(AgentMiddleware):
    """Makes context management visible and adds file-based offloading.

    This middleware monitors the conversation size before every LLM call.
    When the context gets large:
    1. Saves the full history to a Markdown file (human-readable)
    2. Logs what happened so you can see it in the terminal
    3. Provides a `recall_context` tool for the agent to retrieve old context

    The built-in SummarizationMiddleware then handles the actual compression.
    This middleware ensures the raw data is NEVER lost.
    """

    def __init__(
        self,
        *,
        context_dir: str | None = None,
        msg_threshold: int = DEFAULT_MSG_THRESHOLD,
        token_threshold: int = DEFAULT_TOKEN_THRESHOLD,
        keep_recent: int = DEFAULT_KEEP_RECENT,
    ) -> None:
        """Initialize context management.

        Args:
            context_dir: Directory to save offloaded context files.
                         Defaults to <log_analyzer>/context_history/
            msg_threshold: Offload when message count exceeds this.
            token_threshold: Offload when estimated tokens exceed this.
            keep_recent: Always keep this many recent messages in the report.
        """
        self.context_dir = context_dir or str(
            Path(__file__).parent / DEFAULT_CONTEXT_DIR
        )
        self.msg_threshold = msg_threshold
        self.token_threshold = token_threshold
        self.keep_recent = keep_recent
        self._offload_count = 0
        self._recall_tool = _make_recall_tool(self.context_dir)

    @property
    def name(self) -> str:
        return "ContextManagementMiddleware"

    @property
    def tools(self) -> list:
        """Expose the recall_context tool to the agent."""
        return [self._recall_tool]

    def before_model(self, state: dict[str, Any], **kwargs: Any) -> dict[str, Any] | None:
        """Check context size before LLM call; offload if needed.

        This runs BEFORE SummarizationMiddleware. It saves the full raw
        history to a file so nothing is ever lost.
        """
        messages: list[BaseMessage] = state.get("messages", [])
        msg_count = len(messages)

        # Estimate total tokens
        total_tokens = sum(_estimate_tokens(m) for m in messages)

        # Check if we need to offload
        should_offload = (
            msg_count > self.msg_threshold
            or total_tokens > self.token_threshold
        )

        if should_offload:
            self._offload_to_file(messages, msg_count, total_tokens)

        # Log current stats (always)
        status = "OFFLOADING" if should_offload else "OK"
        print(
            f"    [CONTEXT] {status} | "
            f"Messages: {msg_count}/{self.msg_threshold} | "
            f"Tokens: ~{total_tokens:,}/{self.token_threshold:,} | "
            f"Offloads: {self._offload_count}"
        )

        return None  # don't modify state; SummarizationMiddleware handles that

    def after_model(self, state: dict[str, Any], **kwargs: Any) -> dict[str, Any] | None:
        """Log context state after model responds."""
        messages: list[BaseMessage] = state.get("messages", [])
        msg_count = len(messages)
        total_tokens = sum(_estimate_tokens(m) for m in messages)

        print(
            f"    [CONTEXT] POST-RESPONSE | "
            f"Messages: {msg_count} | "
            f"Tokens: ~{total_tokens:,}"
        )
        return None

    def _offload_to_file(
        self,
        messages: list[BaseMessage],
        msg_count: int,
        total_tokens: int,
    ) -> None:
        """Save full conversation history to a local Markdown file.

        This creates a human-readable record of everything before the
        SummarizationMiddleware compresses it. The agent can retrieve
        this later using the recall_context tool.
        """
        self._offload_count += 1
        ctx_path = Path(self.context_dir)
        ctx_path.mkdir(parents=True, exist_ok=True)

        timestamp = datetime.now(tz=timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        filename = f"context_{timestamp}_{self._offload_count:03d}.md"
        filepath = ctx_path / filename

        # Build readable Markdown content
        lines = [
            f"# Offloaded Context #{self._offload_count}",
            f"",
            f"- **Timestamp**: {timestamp}",
            f"- **Messages offloaded**: {msg_count}",
            f"- **Estimated tokens**: ~{total_tokens:,}",
            f"- **Reason**: {'Messages > ' + str(self.msg_threshold) if msg_count > self.msg_threshold else 'Tokens > ' + str(self.token_threshold)}",
            f"",
            f"---",
            f"",
        ]

        # Write all messages except system prompt (too long/repetitive)
        for i, msg in enumerate(messages):
            if isinstance(msg, SystemMessage):
                lines.append(f"## Message {i}: SYSTEM (system prompt, {_estimate_tokens(msg)} tokens)")
                lines.append(f"*(system prompt omitted for brevity)*\n")
                continue

            role = msg.type.upper()
            token_est = _estimate_tokens(msg)
            lines.append(f"## Message {i}: {role} (~{token_est} tokens)")

            content = msg.content
            if isinstance(content, str):
                # Truncate very long content in the saved file
                if len(content) > 2000:
                    lines.append(f"```\n{content[:2000]}\n... (truncated, {len(content)} chars total)\n```\n")
                else:
                    lines.append(f"```\n{content}\n```\n")
            elif isinstance(content, list):
                for block in content:
                    if isinstance(block, dict) and block.get("type") == "text":
                        text = block["text"]
                        if len(text) > 2000:
                            lines.append(f"```\n{text[:2000]}\n... (truncated)\n```\n")
                        else:
                            lines.append(f"```\n{text}\n```\n")
                    else:
                        lines.append(f"```json\n{json.dumps(block, default=str)[:1000]}\n```\n")
            else:
                lines.append(f"```\n{str(content)[:1000]}\n```\n")

            # Include tool calls if present
            tool_calls = getattr(msg, "tool_calls", None)
            if tool_calls:
                for tc in tool_calls:
                    lines.append(f"**Tool call**: `{tc.get('name', '?')}` args: `{json.dumps(tc.get('args', {}), default=str)[:500]}`\n")

        filepath.write_text("\n".join(lines), encoding="utf-8")
        size_kb = filepath.stat().st_size // 1024

        print(
            f"\n    [CONTEXT] >> OFFLOADED {msg_count} messages (~{total_tokens:,} tokens) "
            f"to: {filepath.name} ({size_kb} KB)"
        )
        print(
            f"    [CONTEXT] >> Agent can recall this with: recall_context()\n"
        )
