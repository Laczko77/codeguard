"""Automated feedback collection (reactions & accepted suggestions) to Langfuse (FR-06, CG-210)."""

from __future__ import annotations

import re
from typing import Any, Literal

import httpx
from pydantic import BaseModel, Field

from codeguard.config import Settings
from codeguard.observability.tracing import ReviewTracer

FeedbackSignal = Literal["thumbs_up", "thumbs_down", "suggestion_accepted"]

_TRACE_ID_RE = re.compile(r"<!--\s*codeguard-trace-id:([0-9a-fA-F-]+)\s*-->")

_POSITIVE_REACTIONS: frozenset[str] = frozenset({"+1", "heart", "hooray", "rocket"})
_NEGATIVE_REACTIONS: frozenset[str] = frozenset({"-1", "confused"})


class FeedbackItem(BaseModel):
    """Single user feedback event mapped to a Langfuse trace_id."""

    trace_id: str
    comment_id: int
    signal: FeedbackSignal
    score: float
    source: str = ""


class FeedbackSyncReport(BaseModel):
    """Summary of collected feedback items and Langfuse score submissions."""

    repo: str
    pr_number: int
    trace_ids_found: list[str] = Field(default_factory=list)
    items: list[FeedbackItem] = Field(default_factory=list)
    scores_sent: int = 0


def extract_trace_id_from_comment(body: str) -> str | None:
    """Extract embedded CodeGuard trace_id HTML marker from a PR summary comment."""
    match = _TRACE_ID_RE.search(body or "")
    return match.group(1) if match else None


class FeedbackCollector:
    """Collects GitHub PR reactions & accepted suggestions and pushes scores to Langfuse."""

    def __init__(
        self,
        *,
        github_token: str | None,
        github_api_url: str = "https://api.github.com",
        tracer: ReviewTracer | None = None,
        github_transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._token = github_token
        self._api_url = github_api_url.rstrip("/")
        self._tracer = tracer
        self._transport = github_transport

    def _headers(self) -> dict[str, str]:
        headers = {
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "codeguard-ai/0.1.0",
        }
        if self._token:
            headers["Authorization"] = f"Bearer {self._token}"
        return headers

    def collect_and_sync(
        self,
        *,
        repo: str,
        pr_number: int,
        dry_run: bool = False,
    ) -> FeedbackSyncReport:
        """Fetch PR comments, reactions, and suggestion applies; send scores to Langfuse."""
        report = FeedbackSyncReport(repo=repo, pr_number=pr_number)
        if (not self._token and self._transport is None) or pr_number <= 0:
            return report

        headers = self._headers()
        with httpx.Client(timeout=20.0, transport=self._transport) as client:
            issue_comments: list[dict[str, Any]] = client.get(
                f"{self._api_url}/repos/{repo}/issues/{pr_number}/comments",
                headers=headers,
            ).json()
            review_comments: list[dict[str, Any]] = client.get(
                f"{self._api_url}/repos/{repo}/pulls/{pr_number}/comments",
                headers=headers,
            ).json()
            pr_commits: list[dict[str, Any]] = client.get(
                f"{self._api_url}/repos/{repo}/pulls/{pr_number}/commits",
                headers=headers,
            ).json()

            trace_id: str | None = None
            codeguard_comment_ids: list[int] = []
            for comment in issue_comments if isinstance(issue_comments, list) else []:
                body = str(comment.get("body") or "")
                found_trace = extract_trace_id_from_comment(body)
                if found_trace:
                    trace_id = found_trace
                    if found_trace not in report.trace_ids_found:
                        report.trace_ids_found.append(found_trace)
                if "codeguard-ai-summary" in body and isinstance(comment.get("id"), int):
                    codeguard_comment_ids.append(comment["id"])

            if trace_id is None:
                return report

            for cid in codeguard_comment_ids:
                reactions = client.get(
                    f"{self._api_url}/repos/{repo}/issues/comments/{cid}/reactions",
                    headers=headers,
                ).json()
                self._collect_reactions(reactions, cid, trace_id, "issue_comment", report)

            for rcomment in review_comments if isinstance(review_comments, list) else []:
                body = str(rcomment.get("body") or "")
                cid_raw = rcomment.get("id")
                if not isinstance(cid_raw, int):
                    continue
                if "```suggestion" not in body and "Confidence:" not in body:
                    continue
                reactions = client.get(
                    f"{self._api_url}/repos/{repo}/pulls/comments/{cid_raw}/reactions",
                    headers=headers,
                ).json()
                self._collect_reactions(reactions, cid_raw, trace_id, "review_comment", report)

            # Detect applied GitHub suggestion commits (GitHub labels them "Update <file>" or
            # "Apply suggestions from code review").
            for commit in pr_commits if isinstance(pr_commits, list) else []:
                msg = str(((commit.get("commit") or {}).get("message")) or "").lower()
                if "apply suggestion" in msg or "from code review" in msg:
                    report.items.append(
                        FeedbackItem(
                            trace_id=trace_id,
                            comment_id=0,
                            signal="suggestion_accepted",
                            score=1.0,
                            source="pr_commit",
                        )
                    )

        if not dry_run and self._tracer is not None:
            for item in report.items:
                if self._tracer.record_score(
                    trace_id=item.trace_id,
                    name=f"feedback_{item.signal}",
                    value=item.score,
                    comment=f"{item.source} comment_id={item.comment_id}",
                ):
                    report.scores_sent += 1

        return report

    def _collect_reactions(
        self,
        reactions: Any,
        comment_id: int,
        trace_id: str,
        source: str,
        report: FeedbackSyncReport,
    ) -> None:
        if not isinstance(reactions, list):
            return
        for rx in reactions:
            content = str(rx.get("content") or "")
            if content in _POSITIVE_REACTIONS:
                report.items.append(
                    FeedbackItem(
                        trace_id=trace_id,
                        comment_id=comment_id,
                        signal="thumbs_up",
                        score=1.0,
                        source=source,
                    )
                )
            elif content in _NEGATIVE_REACTIONS:
                report.items.append(
                    FeedbackItem(
                        trace_id=trace_id,
                        comment_id=comment_id,
                        signal="thumbs_down",
                        score=0.0,
                        source=source,
                    )
                )


def collect_pr_feedback(
    *,
    settings: Settings,
    repo: str,
    pr_number: int,
    dry_run: bool = False,
    github_transport: httpx.BaseTransport | None = None,
    langfuse_transport: httpx.BaseTransport | None = None,
) -> FeedbackSyncReport:
    """Convenience helper creating FeedbackCollector from Settings."""
    token = settings.github_token.get_secret_value() if settings.github_token else None
    tracer = ReviewTracer.from_settings(settings, transport=langfuse_transport)
    collector = FeedbackCollector(
        github_token=token,
        github_api_url=settings.github_api_url,
        tracer=tracer,
        github_transport=github_transport,
    )
    return collector.collect_and_sync(repo=repo, pr_number=pr_number, dry_run=dry_run)
