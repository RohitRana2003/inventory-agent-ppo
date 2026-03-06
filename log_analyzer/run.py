#!/usr/bin/env python3
"""Entry point for the Deep Agent Log Analyzer.

Usage:
    # Basic - analyze dummy logs with Ollama/Qwen (default, no API key needed)
    python run.py "Find all errors from the last hour"

    # Point to a specific log directory
    python run.py --log-dir C:\\path\\to\\logs "Summarize today's errors"

    # Use a specific Ollama model
    python run.py --model "ollama:llama3.2" "Detect anomalies in error frequency"

    # Stream output (shows each token as it arrives)
    python run.py --stream "Trace request abc-123"

    # AWS mode (when you have real AWS access)
    python run.py --source aws --log-group /aws/lambda/my-func --region us-east-1 \\
        "Find all TimeoutErrors in the last 24 hours"

Environment Variables (only needed for cloud models):
    ANTHROPIC_API_KEY   Required if using anthropic:claude-*
    OPENAI_API_KEY      Required if using openai:gpt-*
    GOOGLE_API_KEY      Required if using google_genai:gemini-*
    (Ollama runs locally - NO API key required)
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

# Try to load .env file if python-dotenv is installed
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


def _check_dummy_logs(log_dir: str) -> bool:
    """Return True if dummy log files exist; offer to generate them if not."""
    logs_path = Path(log_dir)
    log_files = list(logs_path.glob("*.log")) if logs_path.exists() else []
    if log_files:
        return True

    print(f"\n[!] No .log files found in: {logs_path}")
    answer = input("   Generate dummy AWS Lambda logs now? [Y/n]: ").strip().lower()
    if answer in ("", "y", "yes"):
        gen_script = Path(__file__).parent / "log_analyzer" / "dummy_logs" / "generate_logs.py"
        if gen_script.exists():
            print(f"\n  Running: python {gen_script}\n")
            result = subprocess.run([sys.executable, str(gen_script)], check=False)
            return result.returncode == 0
        print(f"  ERROR: Generator script not found: {gen_script}")
        return False
    return False


def _clear_context_history() -> None:
    """Delete old context offload files from previous runs.

    Each run is an independent conversation, so old context files
    from previous sessions are stale. Start clean every time.
    """
    ctx_dir = Path(__file__).parent / "log_analyzer" / "context_history"
    if not ctx_dir.exists():
        return

    old_files = list(ctx_dir.glob("context_*.md"))
    if old_files:
        for f in old_files:
            f.unlink()
        print(f"    [CLEANUP] Removed {len(old_files)} old context file(s) from previous run(s)")


# ---------------------------------------------------------------------------
# Response printing
# ---------------------------------------------------------------------------

def _print_response(result: dict) -> None:
    """Print the agent's final response from the result dict."""
    messages_out = result.get("messages", [])
    if not messages_out:
        return

    # Find the last AI message
    for msg in reversed(messages_out):
        if msg.type == "ai" and msg.content:
            content = msg.content
            print("\n" + "-" * 60)
            print("[AGENT] Response:")
            print("-" * 60)
            if isinstance(content, list):
                for block in content:
                    if isinstance(block, dict) and block.get("type") == "text":
                        print(block["text"])
            else:
                print(content)
            print("-" * 60 + "\n")
            break


def _run_interactive(agent: object, prompt: str, stream: bool) -> None:
    """Invoke the agent with a question."""
    messages = [{"role": "user", "content": prompt}]

    if stream:
        print("\n" + "-" * 60)
        print("[AGENT] Streaming response:")
        print("-" * 60 + "\n")
        last_content = ""
        for chunk in agent.stream(  # type: ignore[attr-defined]
            {"messages": messages},
            stream_mode="values",
        ):
            msgs = chunk.get("messages", [])
            if msgs:
                last = msgs[-1]
                if hasattr(last, "content") and last.content:
                    content = last.content
                    if isinstance(content, list):
                        for block in content:
                            if isinstance(block, dict) and block.get("type") == "text":
                                text = block["text"]
                                if text != last_content:
                                    print(text, end="", flush=True)
                                    last_content = text
                    elif isinstance(content, str) and content != last_content:
                        print(content, end="", flush=True)
                        last_content = content
        print("\n")
    else:
        print("\n[...] Agent thinking...\n")
        result = agent.invoke(  # type: ignore[attr-defined]
            {"messages": messages},
        )
        _print_response(result)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Deep Agent Log Analyzer",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("prompt", nargs="?", help="Analysis question/task for the agent")
    parser.add_argument(
        "--log-dir",
        default=str(Path(__file__).parent / "log_analyzer" / "dummy_logs"),
        help="Path to log directory (default: log_analyzer/dummy_logs/)",
    )
    parser.add_argument(
        "--source",
        choices=["local", "aws"],
        default="local",
        help="Backend source: 'local' for filesystem, 'aws' for CloudWatch (default: local)",
    )
    parser.add_argument(
        "--model", default=None,
        help="Ollama or cloud model string (default: ollama:qwen3-coder:480b-cloud). "
             "Examples: 'ollama:llama3.2', 'openai:gpt-4o'",
    )
    parser.add_argument("--stream", action="store_true", help="Stream output token by token")
    parser.add_argument("--generate-logs", action="store_true", help="Generate dummy log files and exit")
    # AWS-specific flags
    parser.add_argument("--log-group", default="/aws/lambda/my-function", help="CloudWatch log group")
    parser.add_argument("--region", default="eu-west-1", help="AWS region")

    args = parser.parse_args()

    # ---- Generate dummy logs and exit ----
    if args.generate_logs:
        gen_script = Path(__file__).parent / "log_analyzer" / "dummy_logs" / "generate_logs.py"
        subprocess.run([sys.executable, str(gen_script)], check=True)
        return

    # ---- Interactive mode: ask for prompt if not provided ----
    prompt = args.prompt
    if not prompt:
        print("\n[*] Deep Agent Log Analyzer (Ollama/Qwen)")
        print("    Type your analysis question (or Ctrl+C to exit):\n")
        try:
            prompt = input("  > ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nBye!")
            sys.exit(0)
        if not prompt:
            print("  No prompt provided. Exiting.")
            sys.exit(0)

    # ---- Check dummy logs exist for local mode ----
    if args.source == "local" and not _check_dummy_logs(args.log_dir):
        print("\n[ERROR] Cannot proceed without log files. Exiting.")
        sys.exit(1)

    # ---- Clean up stale context from previous runs ----
    _clear_context_history()

    # ---- Build agent ----
    from log_analyzer.agent import create_log_analyzer_agent  # noqa: PLC0415

    aws_kwargs = {}
    if args.source == "aws":
        aws_kwargs["log_group"] = args.log_group
        aws_kwargs["region"] = args.region

    agent = create_log_analyzer_agent(
        log_dir=args.log_dir,
        source=args.source,
        model=args.model,
        **aws_kwargs,
    )

    # ---- Run ----
    _run_interactive(agent, prompt, stream=args.stream)


if __name__ == "__main__":
    main()
