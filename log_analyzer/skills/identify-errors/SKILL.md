---
name: identify-errors
description: Systematically identify, classify, and count all errors in a set of log files. Use this skill when asked to find errors, exceptions, or failures.
---

# Skill: Identify Errors in Logs

Use this workflow whenever asked to find errors, failures, crashes, or exceptions in log files.

## Step-by-Step Instructions

### 1. Discover Log Files
```
glob("dummy_logs/**/*.log")
```
List all `.log` files available for analysis.

### 2. Search for Error Keywords
For each log file found, use `grep` with these patterns:
- `ERROR` — application-level errors
- `Exception` — Python/Java exceptions
- `CRITICAL` — critical failures
- `Traceback` — Python stack traces
- `Unhandled` — unhandled promise rejections or exceptions
- `REPORT` lines with high duration (>25000 ms) indicate timeout risk

```
grep(pattern="ERROR|Exception|CRITICAL|Traceback", file_path="dummy_logs/lambda_app.log")
```

### 3. Parse and Classify Each Error Line
Use the `parse_lambda_log_entry` tool on each error line to extract:
- `timestamp`
- `requestId`
- `errorType`
- `message`
- `level`

Group by `errorType`.

### 4. Count Error Frequency
Use `summarize_error_stats` to get a count per file and per error type.

### 5. Rank by Severity and Frequency
Order: CRITICAL → ERROR → WARN
Within the same level: highest count first.

### 6. Write the Report
Use `write_file` to save `error_report.md` with:
```markdown
# Error Report
**Time Range**: <start> to <end>
**Files Analyzed**: <list>
**Total Errors**: <count>

## Error Summary by Type
| Error Type | Count | First Seen | Last Seen |
|---|---|---|---|
| TimeoutError | 12 | 2026-03-03T10:00Z | 2026-03-03T12:30Z |
...

## Critical Errors (Full Detail)
...
```

## Notes
- Never read entire log files into context; always use `grep` first
- If a log file is > 100 lines of errors, process it in chunks using `grep` with line offsets
- Always include `requestId` in every error entry for traceability
