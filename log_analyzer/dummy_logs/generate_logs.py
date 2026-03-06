#!/usr/bin/env python3
"""Generate realistic AWS Lambda log files for testing the log analyzer agent.

Produces three files:
  - lambda_app.log     : Mixed traffic (INFO, DEBUG, some errors) - 24 hours
  - lambda_errors.log  : Error-heavy log simulating an incident window - 2 hours
  - lambda_payment.log : Payment service logs - 6 hours, low error rate

Usage:
    python generate_logs.py
    python generate_logs.py --lines 2000 --error-rate 0.15
"""
from __future__ import annotations

import argparse
import json
import math
import random
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

FUNCTION_NAMES = [
    "order-processor",
    "payment-gateway",
    "inventory-service",
    "notification-sender",
    "auth-validator",
]

ERROR_SCENARIOS: list[dict] = [
    {
        "errorType": "TimeoutError",
        "message": "Task timed out after 30.00 seconds",
        "stackTrace": [
            "Traceback (most recent call last):",
            "  File \"/var/task/handler.py\", line 87, in process_order",
            "    result = await db.query(sql, timeout=25)",
            "  File \"/var/task/db/client.py\", line 134, in query",
            "    raise TimeoutError('Task timed out after 30.00 seconds')",
            "TimeoutError: Task timed out after 30.00 seconds",
        ],
        "level": "ERROR",
        "duration_ms_range": (28000, 30100),
    },
    {
        "errorType": "ConnectionError",
        "message": "Failed to connect to RDS cluster: prod-rds.cluster-xyz.eu-west-1.rds.amazonaws.com:5432",
        "stackTrace": [
            "Traceback (most recent call last):",
            "  File \"/var/task/handler.py\", line 45, in lambda_handler",
            "    conn = await get_db_connection()",
            "  File \"/var/task/db/pool.py\", line 67, in get_db_connection",
            "    raise ConnectionError('Failed to connect to RDS cluster: prod-rds...')",
            "ConnectionError: Failed to connect to RDS cluster after 3 retries",
        ],
        "level": "ERROR",
        "duration_ms_range": (5000, 15000),
    },
    {
        "errorType": "JSONDecodeError",
        "message": "Expecting value: line 1 column 1 (char 0) - received empty body",
        "stackTrace": [
            "Traceback (most recent call last):",
            "  File \"/var/task/handler.py\", line 23, in lambda_handler",
            "    body = json.loads(event.get('body', '{}'))",
            "  File \"/usr/lib/python3.11/json/__init__.py\", line 346, in loads",
            "    return _default_decoder.decode(s)",
            "json.decoder.JSONDecodeError: Expecting value: line 1 column 1 (char 0)",
        ],
        "level": "ERROR",
        "duration_ms_range": (50, 200),
    },
    {
        "errorType": "KeyError",
        "message": "KeyError: 'orderId' - missing required field in event payload",
        "stackTrace": [
            "Traceback (most recent call last):",
            "  File \"/var/task/handler.py\", line 34, in lambda_handler",
            "    order_id = event['body']['orderId']",
            "KeyError: 'orderId'",
        ],
        "level": "ERROR",
        "duration_ms_range": (30, 150),
    },
    {
        "errorType": "PermissionError",
        "message": "AccessDenied: User: arn:aws:sts::123456789:assumed-role/lambda-role is not authorized to perform: s3:PutObject",
        "stackTrace": [
            "Traceback (most recent call last):",
            "  File \"/var/task/storage.py\", line 56, in upload_result",
            "    s3.put_object(Bucket=bucket, Key=key, Body=data)",
            "  File \"/usr/local/lib/python3.11/dist-packages/botocore/parsers.py\", line 844",
            "botocore.exceptions.ClientError: AccessDenied: s3:PutObject not authorized",
        ],
        "level": "ERROR",
        "duration_ms_range": (200, 800),
    },
    {
        "errorType": "MemoryError",
        "message": "MemoryError: Unable to allocate 2.1 GiB for array",
        "stackTrace": [
            "Traceback (most recent call last):",
            "  File \"/var/task/processor.py\", line 112, in process_large_dataset",
            "    data = np.load(filepath, allow_pickle=True)",
            "  File \"<__array_function__ internals>\", line 200, in load",
            "MemoryError: Unable to allocate 2.1 GiB for an array",
        ],
        "level": "ERROR",
        "duration_ms_range": (3000, 12000),
    },
    {
        "errorType": "ValidationError",
        "message": "ValidationError: email field: value is not a valid email address",
        "stackTrace": [
            "Traceback (most recent call last):",
            "  File \"/var/task/handler.py\", line 61, in lambda_handler",
            "    user = UserModel(**body)",
            "pydantic.v1.ValidationError: 1 validation error for UserModel",
            "  email: value is not a valid email address (type=value_error.email)",
        ],
        "level": "WARN",
        "duration_ms_range": (40, 180),
    },
    {
        "errorType": "ImportError",
        "message": "ImportError: No module named 'pandas' - check Lambda layer configuration",
        "stackTrace": [
            "Traceback (most recent call last):",
            "  File \"/var/task/handler.py\", line 3, in <module>",
            "    import pandas as pd",
            "ImportError: No module named 'pandas'",
        ],
        "level": "ERROR",
        "duration_ms_range": (100, 500),
    },
]

INFO_MESSAGES = [
    "Handler invoked. Event source: {source}",
    "DB connection established in {ms}ms",
    "Processing {count} records from S3 batch",
    "Cache hit for key: user:{uid}",
    "Request validated successfully",
    "Downstream API responded in {ms}ms",
    "Writing {count} records to DynamoDB",
    "Successfully processed order {id}",
    "Notification queued for delivery",
    "Auth token validated for user:{uid}",
    "Transaction {id} committed successfully",
    "Sending response: HTTP 200 OK",
]

DEBUG_MESSAGES = [
    "Env: production | Region: eu-west-1 | Version: $LATEST",
    "DB pool: {active} active / {max} max connections",
    "Cache status: size={size} items, hit_rate={rate:.1f}%",
    "Payload size: {size} bytes",
    "Starting batch processor: chunk_size=100",
    "X-Ray subsegment opened: {name}",
    "Environment variables loaded: {count} keys",
]

EVENT_SOURCES = ["APIGateway", "SQS", "S3", "EventBridge", "Kinesis", "SNS"]


# ---------------------------------------------------------------------------
# Log Generation Helpers
# ---------------------------------------------------------------------------

def make_request_id() -> str:
    """Generate a unique Lambda-style request ID."""
    return str(uuid.uuid4())


def make_timestamp(base_time: datetime, offset_ms: int) -> str:
    """Format a timestamp as ISO 8601 UTC string."""
    t = base_time + timedelta(milliseconds=offset_ms)
    return t.strftime("%Y-%m-%dT%H:%M:%S.") + f"{t.microsecond // 1000:03d}Z"


def _info_msg() -> str:
    tmpl = random.choice(INFO_MESSAGES)
    return tmpl.format(
        source=random.choice(EVENT_SOURCES),
        ms=random.randint(5, 450),
        count=random.randint(1, 500),
        uid=random.randint(1000, 9999),
        id=str(uuid.uuid4())[:8],
        name="db-query",
    )


def _debug_msg() -> str:
    tmpl = random.choice(DEBUG_MESSAGES)
    return tmpl.format(
        env="production",
        active=random.randint(1, 20),
        max=25,
        size=random.randint(50, 800),
        rate=random.uniform(60, 95),
        count=random.randint(5, 30),
        name="s3-upload",
    )


def make_request_logs(
    base_time: datetime,
    request_id: str,
    function_name: str,
    has_error: bool,
    error_scenario: dict | None = None,
    is_cold_start: bool = False,
) -> list[str]:
    """Generate all log lines for a single Lambda request invocation."""
    lines: list[str] = []

    # --- START line ---
    lines.append(f"START RequestId: {request_id} Version: $LATEST")

    cursor_ms = 0

    # Cold start initialisation messages
    if is_cold_start:
        init_ms = random.randint(150, 1200)
        lines.append(
            f"{make_timestamp(base_time, cursor_ms)}\t{request_id}\tINFO\t"
            f"[COLD START] Lambda initialising - loading dependencies...",
        )
        cursor_ms += init_ms
        lines.append(
            f"{make_timestamp(base_time, cursor_ms)}\t{request_id}\tDEBUG\t"
            f"[COLD START] Init complete in {init_ms}ms - container ready",
        )

    # Normal INFO/DEBUG lines
    n_info = random.randint(2, 5)
    for _ in range(n_info):
        cursor_ms += random.randint(2, 300)
        level = random.choice(["INFO", "INFO", "DEBUG"])
        msg = _info_msg() if level == "INFO" else _debug_msg()
        lines.append(f"{make_timestamp(base_time, cursor_ms)}\t{request_id}\t{level}\t{msg}")

    if has_error and error_scenario:
        cursor_ms += random.randint(50, 2000)
        ts = make_timestamp(base_time, cursor_ms)

        # JSON structured error log (as modern Lambda apps emit)
        error_entry = {
            "timestamp": ts,
            "level": error_scenario["level"],
            "requestId": request_id,
            "functionName": function_name,
            "message": error_scenario["message"],
            "errorType": error_scenario["errorType"],
            "stackTrace": error_scenario["stackTrace"],
        }
        lines.append(json.dumps(error_entry))

        # Plain-text stack trace lines (as Lambda itself also emits)
        for trace_line in error_scenario["stackTrace"]:
            lines.append(f"{ts}\t{request_id}\tERROR\t{trace_line}")

        duration_ms = random.randint(*error_scenario["duration_ms_range"])
    else:
        cursor_ms += random.randint(10, 500)
        duration_ms = cursor_ms + random.randint(5, 200)

    # --- END / REPORT lines ---
    lines.append(f"END RequestId: {request_id}")
    memory_size = 512
    max_memory = random.randint(60, int(memory_size * 0.95))
    billed = math.ceil(duration_ms / 100) * 100
    report = (
        f"REPORT RequestId: {request_id}\t"
        f"Duration: {duration_ms:.2f} ms\t"
        f"Billed Duration: {billed} ms\t"
        f"Memory Size: {memory_size} MB\t"
        f"Max Memory Used: {max_memory} MB"
    )
    if is_cold_start:
        init_ms_report = cursor_ms
        report += f"\tInit Duration: {init_ms_report:.2f} ms"
    lines.append(report)

    return lines


def generate_log_file(
    output_path: Path,
    n_requests: int,
    error_rate: float,
    start_time: datetime,
    cold_start_rate: float = 0.05,
) -> None:
    """Write a complete log file simulating `n_requests` Lambda invocations."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    all_lines: list[str] = []

    current_time = start_time
    for _ in range(n_requests):
        request_id = make_request_id()
        function_name = random.choice(FUNCTION_NAMES)
        has_error = random.random() < error_rate
        error_scenario = random.choice(ERROR_SCENARIOS) if has_error else None
        is_cold_start = random.random() < cold_start_rate

        req_lines = make_request_logs(
            base_time=current_time,
            request_id=request_id,
            function_name=function_name,
            has_error=has_error,
            error_scenario=error_scenario,
            is_cold_start=is_cold_start,
        )
        all_lines.extend(req_lines)
        all_lines.append("")  # blank line separator

        # Requests arrive at ~0.5-3s intervals
        current_time += timedelta(seconds=random.uniform(0.5, 3.0))

    output_path.write_text("\n".join(all_lines), encoding="utf-8")
    size_kb = output_path.stat().st_size // 1024
    print(f"  [OK] {output_path.name} - {n_requests} requests, {size_kb} KB")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Generate dummy AWS Lambda log files")
    parser.add_argument("--lines", type=int, default=600, help="Requests per file (default: 600)")
    parser.add_argument(
        "--error-rate", type=float, default=0.07,
        help="Error rate for lambda_app.log (default: 0.07 = 7%%)",
    )
    args = parser.parse_args()

    out_dir = Path(__file__).parent
    now = datetime.now(tz=timezone.utc)

    print("\n[*] Generating dummy AWS Lambda logs...\n")

    # Normal traffic (last 24 hours, 7% error rate)
    generate_log_file(
        output_path=out_dir / "lambda_app.log",
        n_requests=args.lines,
        error_rate=args.error_rate,
        start_time=now - timedelta(hours=24),
        cold_start_rate=0.04,
    )

    # Incident window (last 2 hours, 35% error rate - simulates an outage)
    generate_log_file(
        output_path=out_dir / "lambda_errors.log",
        n_requests=args.lines // 3,
        error_rate=0.35,
        start_time=now - timedelta(hours=2),
        cold_start_rate=0.15,
    )

    # Payment service (last 6 hours, 2% error rate - healthy service)
    generate_log_file(
        output_path=out_dir / "lambda_payment.log",
        n_requests=args.lines // 4,
        error_rate=0.02,
        start_time=now - timedelta(hours=6),
        cold_start_rate=0.02,
    )

    print(f"\n[DONE] Log files written to: {out_dir.resolve()}")
    print("       lambda_app.log, lambda_errors.log, lambda_payment.log\n")


if __name__ == "__main__":
    main()
