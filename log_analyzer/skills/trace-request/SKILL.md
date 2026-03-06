---
name: trace-request
description: Reconstruct the complete lifecycle of a specific request using its requestId. Use this when asked to trace, debug, or follow a specific request end-to-end.
---

# Skill: Trace a Specific Request

Use this workflow when given a `requestId` to trace the full lifecycle of a single Lambda request.

## Step-by-Step Instructions

### 1. Validate the requestId Format
A Lambda requestId looks like: `abc1234d-5678-efgh-ijkl-mnopqrstuvwx`
If user provides a partial ID, note you'll do a prefix match.

### 2. Search Across All Log Files
```
grep(pattern="<requestId>", file_path="dummy_logs/")
```
Search ALL log files in the directory for this requestId. Each log line for this request will contain the requestId.

### 3. Collect All Matching Lines
Gather every line containing the requestId. These represent:
- `START` line — request began
- Application log lines (INFO, DEBUG, ERROR, WARN)
- `END` line — request ended
- `REPORT` line — billing/performance metrics

### 4. Order by Timestamp
Sort all matching lines chronologically by their ISO 8601 timestamp.

### 5. Parse Each Line
Use `parse_lambda_log_entry` on each line to extract structured data.

### 6. Reconstruct the Timeline
Build a table:
```markdown
| Time (ms offset) | Level | Event |
|---|---|---|
| 0ms     | INFO  | Handler started, event.type=S3 |
| +45ms   | DEBUG | DB connection established |
| +2340ms | ERROR | TimeoutError: RDS query timeout |
| +2345ms | INFO  | Cleanup completed |
| End     | REPORT| Duration: 2345ms, Memory: 178/512 MB |
```

### 7. Identify the Problem Point
- What was the last successful step before the error?
- Was there a cold start? (check REPORT for `Init Duration`)
- Did the request timeout? (check Duration vs. configured timeout)
- What was the error type and stack trace?

### 8. Write the Trace Report
Save to `trace_<requestId_prefix>_report.md`.

## Common Patterns to Look For
- Timeout after cold start → VPC configuration issue
- `ConnectionError` → downstream service unavailable
- `MemoryError` → function needs higher memory allocation
- Long `Init Duration` (>1s) → large dependency loading, consider Lambda layers
