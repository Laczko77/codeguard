"""Langfuse observability tracing with mandatory secret/PII masking (PRD 5.6, NFR)."""

from __future__ import annotations

import logging
import uuid
from datetime import UTC, datetime
from typing import Any

import httpx
from pydantic import BaseModel, Field

from codeguard.config import Settings
from codeguard.safety.secrets import redact_secrets_and_pii

logger = logging.getLogger(__name__)


class TraceRecord(BaseModel):
    """Structured telemetry record for a single CodeGuard PR review execution."""

    trace_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    repo: str
    pr_number: int
    status: str
    review_mode: str | None = None
    architecture: str | None = None
    agent_trace: list[str] = Field(default_factory=list)
    prompt_version: str | None = None
    provider: str | None = None
    model: str | None = None
    iterations: int = 0
    tool_calls_executed: list[str] = Field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    latency_ms: float = 0.0
    secrets_redacted: int = 0
    pii_redacted: int = 0
    injection_attempts: int = 0
    findings_count: int = 0
    inline_comments_posted: int = 0
    dropped_hallucinated_count: int = 0
    doc_drifts_count: int = 0
    masked_summary_preview: str = ""


class TraceResult(BaseModel):
    """Outcome of submitting a trace record to Langfuse."""

    trace_id: str
    sent: bool = False
    error: str | None = None


def build_masked_preview(text: str, max_chars: int = 500) -> str:
    """Redact any secrets/PII from text before sending to telemetry (30-day audit rule)."""
    if not text:
        return ""
    masked = redact_secrets_and_pii(text, use_gitleaks=False).sanitized_text
    if len(masked) > max_chars:
        return masked[:max_chars] + "..."
    return masked


class ReviewTracer:
    """Fail-open Langfuse tracer using REST ingestion API (works with Free Hobby Cloud)."""

    def __init__(
        self,
        *,
        enabled: bool,
        host: str = "https://cloud.langfuse.com",
        public_key: str | None = None,
        secret_key: str | None = None,
        timeout_seconds: float = 10.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._enabled = enabled
        self._host = host.rstrip("/")
        self._public_key = public_key
        self._secret_key = secret_key
        self._timeout = timeout_seconds
        self._transport = transport

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        *,
        transport: httpx.BaseTransport | None = None,
    ) -> ReviewTracer:
        """Create a ReviewTracer configured from Settings."""
        return cls(
            enabled=settings.langfuse_enabled,
            host=settings.langfuse_host,
            public_key=(
                settings.langfuse_public_key.get_secret_value()
                if settings.langfuse_public_key
                else None
            ),
            secret_key=(
                settings.langfuse_secret_key.get_secret_value()
                if settings.langfuse_secret_key
                else None
            ),
            transport=transport,
        )

    def record(self, trace: TraceRecord) -> TraceResult:
        """Send masked trace + generation telemetry to Langfuse (fail-open)."""
        if not self._enabled or not self._public_key or not self._secret_key:
            return TraceResult(trace_id=trace.trace_id, sent=False)

        safe_preview = build_masked_preview(trace.masked_summary_preview)
        batch_events: list[dict[str, Any]] = [
            {
                "id": str(uuid.uuid4()),
                "timestamp": trace.timestamp,
                "type": "trace-create",
                "body": {
                    "id": trace.trace_id,
                    "name": "codeguard-pr-review",
                    "tags": ["codeguard", trace.status, trace.review_mode or "unknown"],
                    "metadata": {
                        "repo": trace.repo,
                        "pr_number": trace.pr_number,
                        "architecture": trace.architecture,
                        "agent_trace": trace.agent_trace,
                        "prompt_version": trace.prompt_version,
                        "iterations": trace.iterations,
                        "tool_calls_executed": trace.tool_calls_executed,
                        "secrets_redacted": trace.secrets_redacted,
                        "pii_redacted": trace.pii_redacted,
                        "injection_attempts": trace.injection_attempts,
                        "findings_count": trace.findings_count,
                        "inline_comments_posted": trace.inline_comments_posted,
                        "dropped_hallucinated_count": trace.dropped_hallucinated_count,
                        "doc_drifts_count": trace.doc_drifts_count,
                    },
                    "output": safe_preview,
                },
            }
        ]

        if trace.provider and trace.model:
            batch_events.append(
                {
                    "id": str(uuid.uuid4()),
                    "timestamp": trace.timestamp,
                    "type": "generation-create",
                    "body": {
                        "id": str(uuid.uuid4()),
                        "traceId": trace.trace_id,
                        "name": "mvp-review-agent",
                        "model": f"{trace.provider}/{trace.model}",
                        "usage": {
                            "input": trace.prompt_tokens,
                            "output": trace.completion_tokens,
                            "total": trace.total_tokens,
                            "unit": "TOKENS",
                        },
                        "metadata": {
                            "latency_ms": trace.latency_ms,
                            "prompt_version": trace.prompt_version,
                        },
                    },
                }
            )

        url = f"{self._host}/api/public/ingestion"
        try:
            with httpx.Client(
                timeout=self._timeout,
                auth=(self._public_key, self._secret_key),
                transport=self._transport,
            ) as client:
                response = client.post(url, json={"batch": batch_events})
                response.raise_for_status()
            return TraceResult(trace_id=trace.trace_id, sent=True)
        except Exception as exc:
            logger.warning("Langfuse trace submission failed (ignored): %s", exc)
            return TraceResult(trace_id=trace.trace_id, sent=False, error=str(exc))

    def record_score(
        self,
        *,
        trace_id: str,
        name: str,
        value: float,
        comment: str = "",
    ) -> bool:
        """Attach a user-feedback score to an existing Langfuse trace_id (fail-open)."""
        if not self._enabled or not self._public_key or not self._secret_key:
            return False

        event = {
            "id": str(uuid.uuid4()),
            "timestamp": datetime.now(UTC).isoformat(),
            "type": "score-create",
            "body": {
                "id": str(uuid.uuid4()),
                "traceId": trace_id,
                "name": name,
                "value": value,
                "comment": build_masked_preview(comment, max_chars=200),
            },
        }
        url = f"{self._host}/api/public/ingestion"
        try:
            with httpx.Client(
                timeout=self._timeout,
                auth=(self._public_key, self._secret_key),
                transport=self._transport,
            ) as client:
                response = client.post(url, json={"batch": [event]})
                response.raise_for_status()
            return True
        except Exception as exc:
            logger.warning("Langfuse score submission failed (ignored): %s", exc)
            return False
