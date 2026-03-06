---
name: summarize-logs
description: Generate an executive summary of all log activity — total requests, success rate, top errors, performance metrics, and key insights. Use when asked for a summary, overview, or daily report.
---

# Skill: Summarize Log Activity

Use this workflow to generate a high-level summary of all log activity for a given time period.

## Step-by-Step Instructions

### 1. Inventory All Log Files
```
ls(path="dummy_logs/")
glob(pattern="dummy_logs/**/*.log")
```
Note: file sizes and modification times to determine time range.

### 2. Gather Aggregate Statistics
```
summarize_error_stats(log_dir="dummy_logs/")
```
This gives you:
- Total log lines per file
- Error/Warning/Info counts per file
- Unique requestId count (total requests)
- Unique error types

### 3. Calculate Key Metrics

From the stats:
```
total_requests = count of START lines
successful_requests = total_requests - error_requests
success_rate = (successful_requests / total_requests) * 100
error_rate = (error_requests / total_requests) * 100
```

For performance (grep REPORT lines):
```
grep(pattern="Duration:", file_path="dummy_logs/")
```
Extract: min duration, max duration, approximate p95 (95th percentile).

### 4. Identify Top Errors
Use `extract_errors_from_file` on each file and aggregate:
- Top 5 error types by count
- Most recent occurrence of each
- Most impactful (longest duration lost to errors)

### 5. Highlight Key Events
- Largest error spike (busiest error minute)
- Fastest response time (best REPORT duration)
- Slowest response time (worst REPORT duration)
- Any cold start events

### 6. Write Executive Summary
Save to `log_summary_<date>.md`:

```markdown
# Lambda Log Analysis Summary
**Period**: <start> — <end>
**Generated**: <now>

## At a Glance
| Metric | Value |
|---|---|
| Total Requests | 1,247 |
| Success Rate | 94.3% |
| Error Rate | 5.7% |
| Avg Duration | 345ms |
| P95 Duration | 2,100ms |
| Cold Starts | 8 |

## Top Errors
1. TimeoutError (42 occurrences) — 33.6% of errors
2. ConnectionError (28 occurrences) — 22.4% of errors
...

## Key Insights
- [Insight 1]
- [Insight 2]

## Recommended Next Steps
1. [Action 1]
2. [Action 2]
```

## Context Management Note
If log files are very large (>10MB), do NOT read them in full.
Instead:
1. Use `grep` to count lines matching each pattern
2. Use `extract_errors_from_file` which handles chunking internally
3. Write intermediate results to `tmp_stats.json` with `write_file`
4. The SummarizationMiddleware will handle context compression automatically
