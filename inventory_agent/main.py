#!/usr/bin/env python3
"""Entry point for the Pharmaceutical Inventory Agent.

Usage:
    # Default -- audit all drugs with Ollama/Qwen
    python -m inventory_agent.main "Audit inventory and recommend orders"

    # Specific query
    python -m inventory_agent.main "Which drugs are at risk of expiry?"

    # Full debug logging (every LLM call, tool, subagent, skill -- end to end)
    python -m inventory_agent.main --debug "Run RL optimizer for all drugs"

Environment Variables (only needed for cloud models):
    ANTHROPIC_API_KEY   Required if using anthropic:claude-*
    OPENAI_API_KEY      Required if using openai:gpt-*
    (Ollama runs locally -- NO API key required)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import textwrap
import time
from datetime import datetime
from typing import Any

# Force UTF-8 output on Windows to avoid cp1252 encoding errors
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# Try to load .env file if python-dotenv is installed
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


# ============================================================================
# Custom Callback Handler -- logs EVERYTHING end to end
# ============================================================================

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage


def _ts() -> str:
    """Compact timestamp for log lines."""
    return datetime.now().strftime("%H:%M:%S.%f")[:-3]


def _indent(text: str, prefix: str = "    | ") -> str:
    """Indent multi-line text with a nice tree prefix."""
    return textwrap.indent(str(text), prefix)


def _truncate(text: str, max_len: int = 2000) -> str:
    """Truncate long text for readability."""
    s = str(text)
    if len(s) > max_len:
        return s[:max_len] + f"\n    ... (truncated, {len(s)} chars total)"
    return s


def _format_messages(messages: list) -> str:
    """Format the messages array that goes INTO the LLM."""
    lines = []
    for i, msg in enumerate(messages):
        # Handle dict-style messages
        if isinstance(msg, dict):
            role = msg.get("role", "unknown")
            content = msg.get("content", "")
        else:
            role = getattr(msg, "type", type(msg).__name__)
            content = getattr(msg, "content", str(msg))

        # Classify
        if isinstance(msg, SystemMessage) or (isinstance(msg, dict) and msg.get("role") == "system"):
            icon = "[SYS]"
        elif isinstance(msg, HumanMessage) or (isinstance(msg, dict) and msg.get("role") == "user"):
            icon = "[USR]"
        elif isinstance(msg, AIMessage) or (isinstance(msg, dict) and msg.get("role") == "assistant"):
            icon = "[AI] "
            # Show tool calls if present
            tool_calls = getattr(msg, "tool_calls", None)
            if tool_calls:
                tc_str = json.dumps([{"name": tc["name"], "args": tc["args"]} for tc in tool_calls], indent=2)
                content = f"{content}\n      TOOL_CALLS: {tc_str}" if content else f"TOOL_CALLS: {tc_str}"
        elif isinstance(msg, ToolMessage) or (isinstance(msg, dict) and msg.get("role") == "tool"):
            icon = "[TOOL]"
            tool_name = getattr(msg, "name", msg.get("name", "unknown") if isinstance(msg, dict) else "unknown")
            content = f"[{tool_name}] {content}"
        else:
            icon = "[???]"

        content_str = _truncate(str(content), 1500)
        lines.append(f"    |  [{i}] {icon} {role}: {content_str}")

    return "\n".join(lines)


class DetailedDebugHandler(BaseCallbackHandler):
    """Callback handler that logs every LLM call, tool invocation, chain step."""

    def __init__(self):
        self._call_count = 0
        self._tool_count = 0
        self._chain_depth = 0
        self._start_time = time.time()

    def _elapsed(self) -> str:
        return f"{time.time() - self._start_time:.1f}s"

    # -- LLM Calls ---------------------------------------------------------

    def on_llm_start(self, serialized: dict, prompts: list[str], **kwargs):
        self._call_count += 1
        model = serialized.get("id", ["?"])
        model_name = model[-1] if isinstance(model, list) else str(model)
        invocation_params = kwargs.get("invocation_params", {})
        model_id = invocation_params.get("model", model_name)

        print(f"\n{'='*80}")
        print(f"  [LLM CALL #{self._call_count}]  [{_ts()}]  elapsed={self._elapsed()}")
        print(f"  Model: {model_id}")
        print(f"{'='*80}")

        if prompts:
            print(f"  >>> INPUT PROMPTS ({len(prompts)} prompt(s)):")
            for i, p in enumerate(prompts):
                print(f"    | Prompt[{i}]:")
                print(_indent(_truncate(p, 2000), "    |   "))
        print()

    def on_chat_model_start(self, serialized: dict, messages: list[list], **kwargs):
        self._call_count += 1
        model = serialized.get("id", ["?"])
        model_name = model[-1] if isinstance(model, list) else str(model)
        invocation_params = kwargs.get("invocation_params", {})
        model_id = invocation_params.get("model", model_name)

        print(f"\n{'='*80}")
        print(f"  [LLM CALL #{self._call_count}]  [{_ts()}]  elapsed={self._elapsed()}")
        print(f"  Model: {model_id}")
        print(f"{'='*80}")

        for batch_idx, msg_batch in enumerate(messages):
            print(f"  >>> INPUT MESSAGES (batch {batch_idx}, {len(msg_batch)} messages):")
            print(_format_messages(msg_batch))
        print()

    def on_llm_end(self, response, **kwargs):
        print(f"  <<< LLM OUTPUT  [{_ts()}]  elapsed={self._elapsed()}")
        for gen_batch in response.generations:
            for gen in gen_batch:
                msg = getattr(gen, "message", None)
                if msg:
                    content = msg.content if msg.content else "(no text content)"
                    print(f"    | [AI] Content: {_truncate(str(content), 1500)}")

                    tool_calls = getattr(msg, "tool_calls", [])
                    if tool_calls:
                        print(f"    | TOOL CALLS REQUESTED ({len(tool_calls)}):")
                        for tc in tool_calls:
                            args_str = json.dumps(tc.get("args", {}), indent=2)
                            print(f"    |   -> {tc['name']}({args_str})")
                else:
                    print(f"    | Raw: {_truncate(gen.text, 1000)}")
        print(f"  {'-'*76}")

    def on_llm_error(self, error, **kwargs):
        print(f"\n  [LLM ERROR]  [{_ts()}]")
        print(f"    | {error}")
        print(f"  {'-'*76}")

    # -- Tool Calls --------------------------------------------------------

    def on_tool_start(self, serialized: dict, input_str: str, **kwargs):
        self._tool_count += 1
        tool_name = serialized.get("name", "unknown_tool")

        print(f"\n  +{'-'*76}+")
        print(f"  | [TOOL #{self._tool_count}]: {tool_name}  [{_ts()}]")
        print(f"  | Input: {_truncate(str(input_str), 1000)}")

    def on_tool_end(self, output, **kwargs):
        print(f"  | Output: {_truncate(str(output), 1500)}")
        print(f"  +{'-'*76}+")

    def on_tool_error(self, error, **kwargs):
        print(f"  | [TOOL ERROR]: {error}")
        print(f"  +{'-'*76}+")

    # -- Chain / Graph Steps -----------------------------------------------

    def on_chain_start(self, serialized, inputs, **kwargs):
        self._chain_depth += 1
        if serialized is None:
            return
        chain_id = serialized.get("id", ["?"])
        name = chain_id[-1] if isinstance(chain_id, list) else str(chain_id)
        run_type = kwargs.get("run_type", "chain")

        # Only log interesting chains (not every internal RunnableSequence)
        if name not in ("RunnableSequence", "RunnableParallel", "RunnableLambda"):
            depth_marker = "  " * min(self._chain_depth, 4)
            print(f"\n{depth_marker}>> CHAIN START: {name}  (type={run_type})  [{_ts()}]")

            # Show inputs if they contain messages (subagent delegation!)
            if isinstance(inputs, dict) and "messages" in inputs:
                msgs = inputs["messages"]
                if msgs and len(msgs) > 0:
                    last_msg = msgs[-1] if isinstance(msgs, list) else msgs
                    content = getattr(last_msg, "content", str(last_msg)) if not isinstance(last_msg, dict) else last_msg.get("content", "")
                    if content and len(str(content)) > 10:
                        print(f"{depth_marker}  Task/Prompt: {_truncate(str(content), 800)}")

    def on_chain_end(self, outputs, **kwargs):
        self._chain_depth = max(0, self._chain_depth - 1)

    def on_chain_error(self, error, **kwargs):
        self._chain_depth = max(0, self._chain_depth - 1)
        print(f"\n  [CHAIN ERROR]: {error}")

    # -- Retriever (skills, memory) ----------------------------------------

    def on_retriever_start(self, serialized: dict, query: str, **kwargs):
        name = serialized.get("name", "retriever")
        print(f"\n  [RETRIEVER START]: {name}  [{_ts()}]")
        print(f"    | Query: {_truncate(query, 500)}")

    def on_retriever_end(self, documents, **kwargs):
        print(f"  [RETRIEVER END]: {len(documents)} documents retrieved")
        for i, doc in enumerate(documents[:3]):
            content = getattr(doc, "page_content", str(doc))
            print(f"    | Doc[{i}]: {_truncate(content, 300)}")


# ============================================================================
# Main
# ============================================================================

def _print_response(result: dict) -> None:
    """Print the agent's final response."""
    messages = result.get("messages", [])
    for msg in reversed(messages):
        if msg.type == "ai" and msg.content:
            content = msg.content
            print("\n" + "-" * 60)
            print("[AGENT] Final Response:")
            print("-" * 60)
            if isinstance(content, list):
                for block in content:
                    if isinstance(block, dict) and block.get("type") == "text":
                        print(block["text"])
            else:
                print(content)
            print("-" * 60 + "\n")
            break


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Pharmaceutical Inventory Agent (DeepAgents PoC)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("prompt", nargs="?", help="Inventory query/task for the agent")
    parser.add_argument("--model", default=None, help="Model string (default: ollama:qwen3-coder:480b-cloud)")
    parser.add_argument("--debug", action="store_true", help="Enable detailed end-to-end logging")

    args = parser.parse_args()

    # Get prompt
    prompt = args.prompt
    if not prompt:
        print("\n[*] Pharmaceutical Inventory Agent (Ollama/Qwen)")
        print("    Type your query (or Ctrl+C to exit):\n")
        try:
            prompt = input("  > ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nBye!")
            sys.exit(0)
        if not prompt:
            print("  No prompt provided. Exiting.")
            sys.exit(0)

    # Build agent
    from inventory_agent.agent import create_inventory_agent
    agent = create_inventory_agent(model=args.model)

    # Configure callbacks
    callbacks = []
    if args.debug:
        import langchain
        langchain.debug = True

        handler = DetailedDebugHandler()
        callbacks.append(handler)

        print()
        print("=" * 80)
        print("  [DEBUG] FULL END-TO-END LOGGING ENABLED")
        print("  Every LLM call, tool invocation, subagent delegation, and")
        print("  skill/memory loading will be traced below.")
        print("=" * 80)
        print(f"\n  Start time : {_ts()}")
        print(f"  User prompt: \"{prompt}\"")
        print(f"  Model      : {args.model or 'ollama:qwen3-coder:480b-cloud'}")
        print()

    # Run
    print("[...] Agent thinking...\n")
    config: dict[str, Any] = {}
    if callbacks:
        config["callbacks"] = callbacks

    result = agent.invoke(
        {"messages": [{"role": "user", "content": prompt}]},
        config=config,
    )

    if args.debug:
        handler = callbacks[0]
        print()
        print("=" * 80)
        print(f"  [DEBUG SUMMARY]")
        print(f"  Total LLM calls : {handler._call_count}")
        print(f"  Total tool calls: {handler._tool_count}")
        print(f"  Total elapsed   : {handler._elapsed()}")
        print("=" * 80)

    _print_response(result)


if __name__ == "__main__":
    main()
