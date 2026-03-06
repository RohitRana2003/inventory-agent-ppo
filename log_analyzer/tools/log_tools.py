"""Custom log analysis tools for the Deep Agent Log Analyzer.

These tools are passed to create_deep_agent(tools=[...]) and are available
to both the main agent and all subagents.
"""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from langchain_core.tools import tool


# ---------------------------------------------------------------------------
# Regex patterns for Lambda log formats
# ---------------------------------------------------------------------------

# Matches: <ISO-timestamp>\t<requestId>\t<LEVEL>\t<message>
_PLAIN_LOG_RE = re.compile(
    r"^(?P<timestamp>\d{4}-\d{2}-\d{2}T[\d:.]+Z)\s+"
    r"(?P<request_id>[0-9a-f-]{36})\s+"
    r"(?P<level>INFO|DEBUG|ERROR|WARN|WARNING|CRITICAL)\s+"
    r"(?P<message>.+)$",
)

# Matches: START RequestId: <uuid> Version: $LATEST
_START_RE = re.compile(r"^START RequestId: (?P<request_id>[0-9a-f-]{36})")

# Matches: REPORT RequestId: <uuid>\tDuration: <ms> ms\t...
_REPORT_RE = re.compile(
    r"^REPORT RequestId: (?P<request_id>[0-9a-f-]{36})\s+"
    r"Duration: (?P<duration>[\d.]+) ms\s+"
    r"Billed Duration: (?P<billed>[\d]+) ms\s+"
    r"Memory Size: (?P<memory_size>\d+) MB\s+"
    r"Max Memory Used: (?P<max_memory>\d+) MB"
    r"(?:\s+Init Duration: (?P<init_duration>[\d.]+) ms)?",
)


# ---------------------------------------------------------------------------
# Tool 1: parse_lambda_log_entry
# ---------------------------------------------------------------------------

@tool
def parse_lambda_log_entry(raw_line: str) -> dict[str, Any]:
    """Parse a single AWS Lambda log line into structured fields.

    Handles three formats:
    - Plain tab-separated: <timestamp> <requestId> <LEVEL> <message>
    - JSON structured: {"timestamp": ..., "level": ..., "errorType": ...}
    - REPORT lines: REPORT RequestId: ... Duration: ... ms ...

    Args:
        raw_line: A single raw log line string from a Lambda log file.

    Returns:
        Dictionary with extracted fields. Always includes `raw` (original line)
        and `format` (one of: "json", "plain", "report", "start", "end", "unknown").
    """
    line = raw_line.strip()

    # --- JSON structured log ---
    if line.startswith("{"):
        try:
            parsed = json.loads(line)
            parsed["format"] = "json"
            parsed.setdefault("raw", line)
            return parsed
        except json.JSONDecodeError:
            pass

    # --- REPORT line ---
    m = _REPORT_RE.match(line)
    if m:
        result = m.groupdict()
        result["format"] = "report"
        result["duration"] = float(result["duration"])
        result["billed"] = int(result["billed"])
        result["memory_size"] = int(result["memory_size"])
        result["max_memory"] = int(result["max_memory"])
        result["cold_start"] = result["init_duration"] is not None
        if result["init_duration"]:
            result["init_duration"] = float(result["init_duration"])
        result["raw"] = line
        return result

    # --- START line ---
    m = _START_RE.match(line)
    if m:
        return {"format": "start", "request_id": m.group("request_id"), "raw": line}

    # --- END line ---
    if line.startswith("END RequestId:"):
        rid = line.split()[-1]
        return {"format": "end", "request_id": rid, "raw": line}

    # --- Plain tab-separated ---
    m = _PLAIN_LOG_RE.match(line)
    if m:
        result = m.groupdict()
        result["format"] = "plain"
        result["raw"] = line
        return result

    # --- Unknown ---
    return {"format": "unknown", "raw": line, "message": line}


# ---------------------------------------------------------------------------
# Tool 2: extract_errors_from_file
# ---------------------------------------------------------------------------

@tool
def extract_errors_from_file(file_path: str) -> list[dict[str, Any]]:
    """Read a log file and extract all ERROR, CRITICAL, and WARN entries.

    Efficiently processes the file line-by-line to avoid loading the full
    content into memory. Parses each error line into structured fields.

    Args:
        file_path: Absolute or relative path to a .log file.

    Returns:
        List of dicts, each representing one error/warning log entry with
        fields: timestamp, level, request_id, message, errorType (if JSON),
        stackTrace (if JSON), format, raw.
    """
    path = Path(file_path)
    if not path.exists():
        return [{"error": f"File not found: {file_path}"}]

    errors: list[dict[str, Any]] = []
    error_keywords = {"ERROR", "CRITICAL", "WARN", "WARNING", "Exception", "Traceback"}

    with path.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            stripped = line.strip()
            if not stripped:
                continue

            # Fast keyword check before expensive parsing
            if not any(kw in stripped for kw in error_keywords):
                continue

            parsed = parse_lambda_log_entry.invoke({"raw_line": stripped})  # type: ignore[attr-defined]
            level = parsed.get("level", "").upper()
            if level in {"ERROR", "CRITICAL", "WARN", "WARNING"} or parsed.get("errorType"):
                errors.append(parsed)

    return errors


# ---------------------------------------------------------------------------
# Tool 3: summarize_error_stats
# ---------------------------------------------------------------------------

@tool
def summarize_error_stats(log_dir: str) -> dict[str, Any]:
    """Aggregate error statistics across all .log files in a directory.

    Counts total lines, error/warning/info counts, unique requestIds, and
    unique error types per file. Produces a rolled-up summary for the directory.

    Args:
        log_dir: Path to the directory containing .log files.

    Returns:
        Dict with keys:
        - total_lines: int
        - total_requests: int (unique requestIds)
        - error_count: int
        - warning_count: int
        - info_count: int
        - error_rate_pct: float
        - error_types: dict mapping errorType → count
        - per_file: list of per-file stats dicts
    """
    directory = Path(log_dir)
    if not directory.exists():
        return {"error": f"Directory not found: {log_dir}"}

    log_files = sorted(directory.glob("*.log"))
    if not log_files:
        return {"error": f"No .log files found in: {log_dir}"}

    totals: dict[str, Any] = {
        "total_lines": 0,
        "total_requests": 0,
        "error_count": 0,
        "warning_count": 0,
        "info_count": 0,
        "debug_count": 0,
        "error_types": {},
        "per_file": [],
    }
    all_request_ids: set[str] = set()

    for log_file in log_files:
        file_stats: dict[str, Any] = {
            "file": log_file.name,
            "lines": 0,
            "requests": 0,
            "errors": 0,
            "warnings": 0,
            "infos": 0,
            "error_types": {},
        }
        file_request_ids: set[str] = set()

        with log_file.open(encoding="utf-8", errors="replace") as f:
            for line in f:
                stripped = line.strip()
                if not stripped:
                    continue

                file_stats["lines"] += 1

                # Track unique request IDs from START lines
                m = _START_RE.match(stripped)
                if m:
                    rid = m.group("request_id")
                    file_request_ids.add(rid)
                    all_request_ids.add(rid)
                    continue

                # Count levels
                for level in ("ERROR", "CRITICAL", "WARN", "WARNING", "INFO", "DEBUG"):
                    if level in stripped:
                        if level in ("ERROR", "CRITICAL"):
                            file_stats["errors"] += 1
                        elif level in ("WARN", "WARNING"):
                            file_stats["warnings"] += 1
                        elif level == "INFO":
                            file_stats["infos"] += 1
                        break

                # Count error types from JSON lines
                if stripped.startswith("{") and "errorType" in stripped:
                    try:
                        parsed = json.loads(stripped)
                        et = parsed.get("errorType", "Unknown")
                        file_stats["error_types"][et] = file_stats["error_types"].get(et, 0) + 1
                        totals["error_types"][et] = totals["error_types"].get(et, 0) + 1
                    except json.JSONDecodeError:
                        pass

        file_stats["requests"] = len(file_request_ids)
        totals["total_lines"] += file_stats["lines"]
        totals["error_count"] += file_stats["errors"]
        totals["warning_count"] += file_stats["warnings"]
        totals["info_count"] += file_stats["infos"]
        totals["per_file"].append(file_stats)

    totals["total_requests"] = len(all_request_ids)
    total_req = totals["total_requests"] or 1
    totals["error_rate_pct"] = round(totals["error_count"] / total_req * 100, 2)

    # Sort error_types by count descending
    totals["error_types"] = dict(
        sorted(totals["error_types"].items(), key=lambda x: x[1], reverse=True)
    )
    return totals


# ---------------------------------------------------------------------------
# Tool 4: generate_time_report
# ---------------------------------------------------------------------------

@tool
def generate_time_report(log_dir: str, hours: int = 6) -> str:
    """Generate a time-bucketed error frequency report for anomaly detection.

    Scans all .log files in the directory, extracts timestamps from error lines,
    and returns a Markdown table of error counts per hour bucket.

    Args:
        log_dir: Path to the directory containing .log files.
        hours: Number of hours to analyse going back from now (default 6).

    Returns:
        A Markdown formatted table string with columns:
        Hour (UTC) | Errors | Warnings | Total Lines | Error Rate
    """
    directory = Path(log_dir)
    if not directory.exists():
        return f"ERROR: Directory not found: {log_dir}"

    now = datetime.now(tz=timezone.utc)
    # Create hourly buckets: {hour_key: {errors, warnings, total}}
    buckets: dict[str, dict[str, int]] = {}
    for h in range(hours):
        bucket_time = now.replace(minute=0, second=0, microsecond=0)
        from datetime import timedelta
        key = (bucket_time - timedelta(hours=h)).strftime("%Y-%m-%dT%H:00Z")
        buckets[key] = {"errors": 0, "warnings": 0, "total": 0}

    timestamp_re = re.compile(r"(\d{4}-\d{2}-\d{2}T\d{2}):\d{2}:\d{2}")

    for log_file in directory.glob("*.log"):
        with log_file.open(encoding="utf-8", errors="replace") as f:
            for line in f:
                stripped = line.strip()
                if not stripped:
                    continue

                m = timestamp_re.search(stripped)
                if not m:
                    continue

                # Find which bucket this line belongs to
                hour_str = m.group(1) + ":00Z"
                if hour_str not in buckets:
                    continue

                buckets[hour_str]["total"] += 1
                if any(kw in stripped for kw in ("ERROR", "CRITICAL", "Exception", "Traceback")):
                    buckets[hour_str]["errors"] += 1
                elif any(kw in stripped for kw in ("WARN", "WARNING")):
                    buckets[hour_str]["warnings"] += 1

    # Build Markdown table
    rows = ["| Hour (UTC) | Errors | Warnings | Total Lines | Error Rate |"]
    rows.append("|---|---|---|---|---|")
    for key in sorted(buckets.keys()):
        b = buckets[key]
        total = b["total"] or 1
        rate = f"{b['errors'] / total * 100:.1f}%"
        spike = " ⚠️" if b["errors"] / total > 0.1 else ""
        rows.append(f"| {key} | {b['errors']} | {b['warnings']} | {b['total']} | {rate}{spike} |")

    return "\n".join(rows)
