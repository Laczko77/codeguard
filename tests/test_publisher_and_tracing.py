"""Unit and integration tests for Epic 1.5 (PR Publisher) and Epic 1.6 (Langfuse Tracing)."""

from __future__ import annotations

import json
from pathlib import Path

import httpx

from codeguard.agents.schemas import DocDriftItem, PRReviewOutput, ReviewFinding
from codeguard.config import Settings
from codeguard.github.client import PRMetadata
from codeguard.github.diff import parse_unified_diff
from codeguard.github.filter import filter_pr_diff
from codeguard.github.publisher import (
    SUMMARY_MARKER,
    GitHubReviewPublisher,
    format_inline_comment_body,
    validate_findings_against_diff,
)
from codeguard.llm.router import FreeTierLLMRouter
from codeguard.observability.tracing import ReviewTracer, TraceRecord
from codeguard.runner import run_pr_review

PR_DIFF = """\
diff --git a/src/auth.py b/src/auth.py
index 1111111..2222222 100644
--- a/src/auth.py
+++ b/src/auth.py
@@ -10,3 +10,4 @@ def verify(user, token):
     if not token:
         return False
+    return user.token == token
"""


def test_deterministic_diff_line_validation() -> None:
    filtered = filter_pr_diff(parse_unified_diff(PR_DIFF))
    output = PRReviewOutput(
        summary="Timing attack risk in token comparison.",
        risk_level="HIGH",
        findings=[
            ReviewFinding(
                file_path="src/auth.py",
                line_number=12,
                severity="HIGH",
                category="security",
                issue_description="Non-constant-time comparison allows timing attacks.",
                evidence_quote="return user.token == token",
                suggested_fix="    return hmac.compare_digest(user.token, token)",
                confidence_score=0.92,
            ),
            ReviewFinding(
                file_path="src/auth.py",
                line_number=11,
                severity="MEDIUM",
                category="maintainability",
                issue_description="Add explicit type annotation for token.",
                evidence_quote="if not token:",
                confidence_score=0.82,
            ),
            ReviewFinding(
                file_path="src/nonexistent.py",
                line_number=5,
                severity="CRITICAL",
                category="security",
                issue_description="Hallucinated file path.",
                evidence_quote="secret = 1",
                confidence_score=0.95,
            ),
            ReviewFinding(
                file_path="src/auth.py",
                line_number=999,
                severity="HIGH",
                category="logic",
                issue_description="Hallucinated line number and quote.",
                evidence_quote="totally_fabricated_code()",
                confidence_score=0.90,
            ),
            ReviewFinding(
                file_path="src/auth.py",
                line_number=250,
                severity="HIGH",
                category="logic",
                issue_description="Valid evidence quote despite line drift.",
                evidence_quote="return user.token == token",
                confidence_score=0.88,
            ),
        ],
    )

    plan = validate_findings_against_diff(output, filtered)
    assert len(plan.inline_findings) == 1
    assert plan.inline_findings[0].line_number == 12
    assert len(plan.summary_findings) == 2
    assert plan.dropped_hallucinated_count == 2


def test_github_review_publisher_formats_suggestions_and_doc_drift() -> None:
    filtered = filter_pr_diff(parse_unified_diff(PR_DIFF))
    finding = ReviewFinding(
        file_path="src/auth.py",
        line_number=12,
        severity="HIGH",
        category="security",
        issue_description="Use constant-time comparison.",
        evidence_quote="return user.token == token",
        suggested_fix="    return hmac.compare_digest(user.token, token)",
        confidence_score=0.93,
    )
    inline_md = format_inline_comment_body(finding)
    assert "```suggestion" in inline_md
    assert "hmac.compare_digest" in inline_md

    output = PRReviewOutput(
        summary="Token check needs constant-time comparison.",
        risk_level="HIGH",
        findings=[finding],
        doc_drifts=[
            DocDriftItem(
                doc_path="README.md",
                related_code_path="src/auth.py",
                drift_description="Docs should note constant-time HMAC verification.",
                suggested_update="Requires `hmac.compare_digest` compatible str tokens.",
                confidence_score=0.89,
            )
        ],
    )

    posted_payloads: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        posted_payloads.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, json={"id": 98765})

    publisher = GitHubReviewPublisher(
        token="ghp_test",
        transport=httpx.MockTransport(handler),
    )
    meta = PRMetadata(repo="acme/demo", pr_number=42, head_sha="deadbeef")
    pub_res = publisher.publish(
        metadata=meta,
        filtered_diff=filtered,
        review_output=output,
        provider="gemini",
        model="gemini-2.5-flash",
        secrets_redacted=1,
    )

    assert pub_res.posted is True
    assert pub_res.review_id == 98765
    assert pub_res.inline_comments_count == 1
    assert SUMMARY_MARKER in pub_res.summary_markdown
    assert "Documentation Drift (Doc-Sync)" in pub_res.summary_markdown
    assert len(posted_payloads) == 1
    assert posted_payloads[0]["event"] == "COMMENT"
    assert posted_payloads[0]["commit_id"] == "deadbeef"


def test_langfuse_tracer_masks_secrets_and_is_fail_open() -> None:
    captured_batches: list[dict[str, object]] = []

    def lf_handler(request: httpx.Request) -> httpx.Response:
        captured_batches.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(207, json={"successes": []})

    leaked_token = "ghp_" + "SecretTokenShouldBeMasked123456"
    tracer = ReviewTracer(
        enabled=True,
        host="https://cloud.langfuse.com",
        public_key="pk-lf-123",
        secret_key="sk-lf-456",
        transport=httpx.MockTransport(lf_handler),
    )
    res = tracer.record(
        TraceRecord(
            repo="acme/demo",
            pr_number=42,
            status="completed",
            review_mode="full",
            prompt_version="1.0.0",
            provider="gemini",
            model="gemini-2.5-flash",
            total_tokens=200,
            latency_ms=420.5,
            masked_summary_preview=f"Summary with leaked {leaked_token}",
        )
    )
    assert res.sent is True
    payload_str = json.dumps(captured_batches[0])
    assert leaked_token not in payload_str
    assert "[REDACTED_SECRET]" in payload_str

    failing_tracer = ReviewTracer(
        enabled=True,
        public_key="pk-lf-123",
        secret_key="sk-lf-456",
        transport=httpx.MockTransport(lambda _r: httpx.Response(500, text="Down")),
    )
    fail_res = failing_tracer.record(
        TraceRecord(repo="acme/demo", pr_number=42, status="completed")
    )
    assert fail_res.sent is False
    assert fail_res.error is not None


def test_end_to_end_runner_publishes_and_traces(tmp_path: Path) -> None:
    event_file = tmp_path / "event.json"
    event_file.write_text(
        json.dumps(
            {
                "action": "opened",
                "repository": {"full_name": "acme/demo"},
                "pull_request": {
                    "number": 7,
                    "title": "Auth update",
                    "body": "",
                    "user": {"login": "dev"},
                    "base": {"ref": "main", "sha": "aaa"},
                    "head": {"ref": "feat", "sha": "bbb"},
                },
            }
        ),
        encoding="utf-8",
    )

    def gh_handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return httpx.Response(200, text=PR_DIFF)
        return httpx.Response(200, json={"id": 555})

    def llm_handler(_request: httpx.Request) -> httpx.Response:
        body = {
            "summary": "Check constant-time token comparison.",
            "risk_level": "HIGH",
            "findings": [
                {
                    "file_path": "src/auth.py",
                    "line_number": 12,
                    "severity": "HIGH",
                    "category": "security",
                    "issue_description": "Use hmac.compare_digest.",
                    "evidence_quote": "return user.token == token",
                    "suggested_fix": "    return hmac.compare_digest(user.token, token)",
                    "confidence_score": 0.91,
                }
            ],
            "doc_drifts": [],
        }
        return httpx.Response(
            200,
            json={
                "candidates": [{"content": {"parts": [{"text": json.dumps(body)}]}}],
                "usageMetadata": {"totalTokenCount": 111},
            },
        )

    settings = Settings(
        _env_file=None,
        github_token="ghp_test",
        gemini_api_key="gem_test",
        agent_architecture="single_agent",
        langfuse_enabled=True,
        langfuse_public_key="pk-lf-1",
        langfuse_secret_key="sk-lf-1",
    )
    router = FreeTierLLMRouter.from_settings(settings, transport=httpx.MockTransport(llm_handler))
    tracer = ReviewTracer.from_settings(
        settings,
        transport=httpx.MockTransport(lambda _r: httpx.Response(207, json={})),
    )

    result = run_pr_review(
        settings=settings,
        event_path=event_file,
        transport=httpx.MockTransport(gh_handler),
        llm_router=router,
        tracer=tracer,
    )
    assert result.status == "completed"
    assert result.exit_code == 0
    assert result.published_review is not None
    assert result.published_review.posted is True
    assert result.published_review.review_id == 555
    assert result.published_review.inline_comments_count == 1
    assert result.trace_id is not None
    assert result.trace_sent is True
