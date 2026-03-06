"""Pluggable log backend system for the Deep Agent Log Analyzer.

Supports two backends:
  - LocalLogBackend:      Wraps FilesystemBackend for local/dummy log files
  - AWSLambdaLogBackend:  Stub for CloudWatch Logs — 
Factory:
    backend = get_log_backend("local", root_dir="./log_analyzer", log_dir="./dummy_logs")
    backend = get_log_backend("aws",   log_group="/aws/lambda/my-func", region="eu-west-1")

Swap the source string and the rest of the agent works identically.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from deepagents.backends import FilesystemBackend
from deepagents.backends.protocol import BackendProtocol


# ---------------------------------------------------------------------------
# Local Log Backend
# ---------------------------------------------------------------------------

class LocalLogBackend(FilesystemBackend):
    """A FilesystemBackend specialised for local log directories.

    Inherits all file operations (read_file, write_file, ls, glob, grep)
    from FilesystemBackend. Adds:
      - Validates that root_dir exists
      - Prints a startup banner so the user knows which log dir is active

    The agent's `skills/`, `AGENTS.md`, and log files all live under root_dir.
    """

    def __init__(self, root_dir: str, log_subdir: str = "dummy_logs") -> None:
        """Initialise the local log backend.

        Args:
            root_dir: Absolute path to the log_analyzer/ directory.
                      Skills and AGENTS.md are expected here.
            log_subdir: Subdirectory under root_dir containing the .log files.
        """
        root = Path(root_dir).resolve()
        if not root.exists():
            raise FileNotFoundError(f"LocalLogBackend: root_dir does not exist: {root}")

        super().__init__(root_dir=str(root))
        self.log_subdir = log_subdir
        log_path = root / log_subdir
        log_files = list(log_path.glob("*.log")) if log_path.exists() else []

        print(
            f"\n📁  LocalLogBackend active\n"
            f"    Root  : {root}\n"
            f"    Logs  : {log_path} ({len(log_files)} .log file(s) found)\n"
        )


# ---------------------------------------------------------------------------
# AWS Lambda Log Backend (Stub)
# ---------------------------------------------------------------------------

class AWSLambdaLogBackend:
    """Backend that fetches logs from AWS CloudWatch Logs.

    ⚠️  STUB — implement the methods below when you have real AWS access.

    To use:
        1. pip install boto3
        2. Set AWS credentials (env vars, ~/.aws/credentials, or IAM role)
        3. Implement read(), ls_info(), grep_raw() using CloudWatch API calls
        4. Pass to create_log_analyzer_agent(source="aws", log_group=..., region=...)

    The agent code does NOT change — only the backend.
    """

    def __init__(
        self,
        log_group: str,
        region: str = "eu-west-1",
        start_hours_ago: int = 24,
    ) -> None:
        """Initialise the AWS CloudWatch Logs backend.

        Args:
            log_group: CloudWatch log group name, e.g. "/aws/lambda/my-function".
            region: AWS region where the Lambda function is deployed.
            start_hours_ago: How many hours back to fetch logs (default 24).
        """
        self.log_group = log_group
        self.region = region
        self.start_hours_ago = start_hours_ago

        # Uncomment when boto3 is available:
        # import boto3
        # self._client = boto3.client("logs", region_name=region)

        print(
            f"\n☁️   AWSLambdaLogBackend (STUB)\n"
            f"    Log group : {log_group}\n"
            f"    Region    : {region}\n"
            f"    NOTE      : Implement read() / grep_raw() to enable real AWS access\n"
        )

    # ------------------------------------------------------------------
    # BackendProtocol interface — stub implementations with comments
    # ------------------------------------------------------------------

    def read(self, path: str) -> str:
        """Fetch log events from CloudWatch for a given stream or time range.

        Real implementation:
            import boto3, time
            client = boto3.client("logs", region_name=self.region)
            response = client.filter_log_events(
                logGroupName=self.log_group,
                logStreamNames=[path],   # path = stream name
                startTime=int((time.time() - 3600 * self.start_hours_ago) * 1000),
                endTime=int(time.time() * 1000),
            )
            return "\\n".join(e["message"] for e in response["events"])
        """
        raise NotImplementedError(
            "AWSLambdaLogBackend.read() is a stub. "
            "Implement using boto3 CloudWatch filter_log_events API."
        )

    async def aread(self, path: str) -> str:
        """Async version of read(). Use aioboto3 for async CloudWatch calls."""
        raise NotImplementedError("AWSLambdaLogBackend.aread() — implement with aioboto3")

    def write(self, path: str, content: str) -> None:
        """Write analysis output to S3 (logs are read-only in CloudWatch).

        Real implementation:
            import boto3
            s3 = boto3.client("s3")
            s3.put_object(
                Bucket="my-log-analysis-output",
                Key=f"reports/{path}",
                Body=content.encode(),
            )
        """
        raise NotImplementedError(
            "AWSLambdaLogBackend.write() — implement as S3 put_object for analysis output"
        )

    async def awrite(self, path: str, content: str) -> None:
        """Async write."""
        raise NotImplementedError("AWSLambdaLogBackend.awrite() — implement with aioboto3 S3")

    def ls_info(self, path: str) -> list[dict[str, Any]]:
        """List CloudWatch log streams in the log group.

        Real implementation:
            client = boto3.client("logs", region_name=self.region)
            streams = client.describe_log_streams(
                logGroupName=self.log_group,
                orderBy="LastEventTime",
                descending=True,
                limit=50,
            )
            return [
                {
                    "name": s["logStreamName"],
                    "type": "file",
                    "size": s.get("storedBytes", 0),
                    "last_event": s.get("lastEventTimestamp"),
                }
                for s in streams["logStreams"]
            ]
        """
        raise NotImplementedError(
            "AWSLambdaLogBackend.ls_info() — implement using describe_log_streams"
        )

    async def als_info(self, path: str) -> list[dict[str, Any]]:
        """Async ls_info."""
        raise NotImplementedError("AWSLambdaLogBackend.als_info() — implement with aioboto3")

    def grep_raw(self, pattern: str, file_path: str, flags: str = "") -> list[str]:
        """Search CloudWatch logs using filter_log_events with a filter pattern.

        Real implementation:
            import re
            client = boto3.client("logs", region_name=self.region)
            response = client.filter_log_events(
                logGroupName=self.log_group,
                filterPattern=f'"{pattern}"',   # CloudWatch filter syntax
                startTime=int((time.time() - 3600 * self.start_hours_ago) * 1000),
            )
            re_flags = re.IGNORECASE if "i" in flags else 0
            compiled = re.compile(pattern, re_flags)
            return [
                e["message"] for e in response["events"]
                if compiled.search(e["message"])
            ]
        """
        raise NotImplementedError(
            "AWSLambdaLogBackend.grep_raw() — implement using filter_log_events"
        )

    async def agrep_raw(self, pattern: str, file_path: str, flags: str = "") -> list[str]:
        """Async grep_raw."""
        raise NotImplementedError("AWSLambdaLogBackend.agrep_raw() — implement with aioboto3")

    def delete(self, path: str) -> None:
        """Logs are immutable in CloudWatch — deletion not supported."""
        msg = "CloudWatch logs cannot be deleted via the agent backend."
        raise PermissionError(msg)

    async def adelete(self, path: str) -> None:
        """Async delete — not supported."""
        await self.delete(path)  # type: ignore[misc]


# ---------------------------------------------------------------------------
# Backend Factory
# ---------------------------------------------------------------------------

def get_log_backend(
    source: Literal["local", "aws"],
    *,
    root_dir: str | None = None,
    log_dir: str | None = None,
    log_group: str = "/aws/lambda/my-function",
    region: str = "eu-west-1",
    start_hours_ago: int = 24,
) -> BackendProtocol | LocalLogBackend:
    """Return the correct backend based on the source parameter.

    Args:
        source: "local" for LocalLogBackend, "aws" for AWSLambdaLogBackend.
        root_dir: (local only) Path to the log_analyzer/ root directory.
        log_dir: (local only) Path to the directory containing .log files.
        log_group: (aws only) CloudWatch log group name.
        region: (aws only) AWS region.
        start_hours_ago: (aws only) How many hours back to fetch logs.

    Returns:
        A configured backend instance.

    Example:
        # Local development with dummy logs
        backend = get_log_backend("local", root_dir="./log_analyzer")

        # Real AWS (once AWSLambdaLogBackend is implemented)
        backend = get_log_backend(
            "aws",
            log_group="/aws/lambda/order-processor",
            region="us-east-1",
        )
    """
    if source == "local":
        if root_dir is None:
            root_dir = str(Path(__file__).parent.parent)
        # Determine log subdir relative to root_dir
        root = Path(root_dir).resolve()
        if log_dir:
            log_path = Path(log_dir).resolve()
            subdir = str(log_path.relative_to(root)) if log_path.is_relative_to(root) else "dummy_logs"
        else:
            subdir = "dummy_logs"
        return LocalLogBackend(root_dir=str(root), log_subdir=subdir)

    if source == "aws":
        return AWSLambdaLogBackend(  # type: ignore[return-value]
            log_group=log_group,
            region=region,
            start_hours_ago=start_hours_ago,
        )

    msg = f"Unknown source: {source!r}. Must be 'local' or 'aws'."
    raise ValueError(msg)
