"""Deterministic diff line validation and GitHub PR Review publishing (CG-116, CG-117)."""

from __future__ import annotations

from typing import Any

import httpx
from pydantic import BaseModel, Field

from codeguard.agents.schemas import DocDriftItem, PRReviewOutput, ReviewFinding
from codeguard.github.client import GitHubClientError, PRMetadata
from codeguard.github.diff import DiffFile
from codeguard.github.filter import FilteredPRDiff

SUMMARY_MARKER = "<!-- codeguard-ai-summary -->"


class ValidatedReviewPlan(BaseModel):
    """Result of deterministic validation of AI findings against PR diff lines."""

    inline_findings: list[ReviewFinding] = Field(default_factory=list)
    summary_findings: list[ReviewFinding] = Field(default_factory=list)
    dropped_hallucinated_count: int = 0


class PublishedReviewResult(BaseModel):
    """Metadata returned after posting (or dry-running) a PR review."""

    posted: bool
    review_id: int | None = None
    inline_comments_count: int = 0
    dropped_hallucinated_count: int = 0
    summary_markdown: str


def _normalize_repo_path(path: str) -> str:
    return path.replace("\\", "/").lstrip("./")


def validate_findings_against_diff(
    review_output: PRReviewOutput,
    filtered_diff: FilteredPRDiff,
) -> ValidatedReviewPlan:
    """Validate AI findings deterministically against diff paths and visible line numbers."""
    files_by_path: dict[str, DiffFile] = {
        _normalize_repo_path(f.path): f for f in filtered_diff.files if f.status != "removed"
    }

    inline_findings: list[ReviewFinding] = []
    summary_findings: list[ReviewFinding] = []
    dropped = 0

    for finding in review_output.findings:
        norm_path = _normalize_repo_path(finding.file_path)
        diff_file = files_by_path.get(norm_path)
        if diff_file is None:
            dropped += 1
            continue

        visible_lines = diff_file.visible_new_lines()
        if finding.line_number in visible_lines:
            normalized_finding = finding.model_copy(update={"file_path": diff_file.path})
            if finding.severity in {"CRITICAL", "HIGH"}:
                inline_findings.append(normalized_finding)
            else:
                summary_findings.append(normalized_finding)
            continue

        # Line number is not in diff hunks: keep in summary only if evidence quote is verified.
        if finding.evidence_quote.strip() and finding.evidence_quote.strip() in diff_file.raw_patch:
            summary_findings.append(finding.model_copy(update={"file_path": diff_file.path}))
        else:
            dropped += 1

    return ValidatedReviewPlan(
        inline_findings=inline_findings,
        summary_findings=summary_findings,
        dropped_hallucinated_count=dropped,
    )


def format_inline_comment_body(finding: ReviewFinding) -> str:
    """Format an inline PR comment with optional GitHub `suggestion` code block."""
    parts: list[str] = [
        f"**[{finding.severity}] ({finding.category})** — {finding.issue_description}",
        "",
        f"> Evidence: `{finding.evidence_quote.strip()}`",
    ]
    if finding.suggested_fix.strip():
        parts.extend(
            [
                "",
                "```suggestion",
                finding.suggested_fix.rstrip("\n"),
                "```",
            ]
        )
    parts.append(f"\n<sub>Confidence: {finding.confidence_score:.2f}</sub>")
    return "\n".join(parts)


def format_pr_summary_markdown(
    *,
    review_output: PRReviewOutput,
    plan: ValidatedReviewPlan,
    provider: str = "",
    model: str = "",
    secrets_redacted: int = 0,
    pii_redacted: int = 0,
    trace_id: str | None = None,
) -> str:
    """Render structured PR Summary Markdown including Doc-Drift and safety metadata."""
    lines: list[str] = [SUMMARY_MARKER]
    if trace_id:
        lines.append(f"<!-- codeguard-trace-id:{trace_id} -->")
    lines.extend(
        [
            "## CodeGuard AI Review Summary",
            "",
            f"**Risk Level:** `{review_output.risk_level}`",
            "",
            review_output.summary,
        ]
    )

    if plan.inline_findings:
        lines.extend(
            [
                "",
                f"### Inline Findings ({len(plan.inline_findings)})",
                f"Posted {len(plan.inline_findings)} high-priority inline comment(s) on the diff.",
            ]
        )

    if plan.summary_findings:
        lines.extend(["", "### Additional Findings"])
        for f in plan.summary_findings:
            lines.append(
                f"- **[{f.severity}]** `{f.file_path}:{f.line_number}` — {f.issue_description}"
            )

    if review_output.doc_drifts:
        lines.extend(["", "### Documentation Drift (Doc-Sync)"])
        for drift in review_output.doc_drifts:
            lines.extend(_format_doc_drift_block(drift))

    footer_items: list[str] = []
    if provider and model:
        footer_items.append(f"Model: `{provider}/{model}`")
    if secrets_redacted or pii_redacted:
        footer_items.append(
            f"Redacted before LLM: {secrets_redacted} secret(s), {pii_redacted} PII"
        )
    if plan.dropped_hallucinated_count:
        footer_items.append(
            f"Filtered unverified findings: {plan.dropped_hallucinated_count}"
        )
    if footer_items:
        lines.extend(["", "---", "<sub>" + " | ".join(footer_items) + "</sub>"])

    return "\n".join(lines).strip()


def _format_doc_drift_block(drift: DocDriftItem) -> list[str]:
    block = [
        f"- **`{drift.doc_path}`** (triggered by `{drift.related_code_path}`): "
        f"{drift.drift_description}"
    ]
    if drift.suggested_update.strip():
        block.extend(
            [
                "  ```markdown",
                f"  {drift.suggested_update.strip()}",
                "  ```",
            ]
        )
    return block


class GitHubReviewPublisher:
    """Publishes validated summary + inline suggestion comments to a GitHub PR."""

    def __init__(
        self,
        *,
        token: str | None,
        api_url: str = "https://api.github.com",
        timeout_seconds: float = 20.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._token = token
        self._api_url = api_url.rstrip("/")
        self._timeout = timeout_seconds
        self._transport = transport

    def publish(
        self,
        *,
        metadata: PRMetadata,
        filtered_diff: FilteredPRDiff,
        review_output: PRReviewOutput,
        provider: str = "",
        model: str = "",
        secrets_redacted: int = 0,
        pii_redacted: int = 0,
        trace_id: str | None = None,
        dry_run: bool = False,
    ) -> PublishedReviewResult:
        """Validate findings against the diff and post a single PR review to GitHub."""
        plan = validate_findings_against_diff(review_output, filtered_diff)
        summary_md = format_pr_summary_markdown(
            review_output=review_output,
            plan=plan,
            provider=provider,
            model=model,
            secrets_redacted=secrets_redacted,
            pii_redacted=pii_redacted,
            trace_id=trace_id,
        )

        if dry_run or (not self._token and self._transport is None) or metadata.pr_number <= 0:
            return PublishedReviewResult(
                posted=False,
                inline_comments_count=len(plan.inline_findings),
                dropped_hallucinated_count=plan.dropped_hallucinated_count,
                summary_markdown=summary_md,
            )

        inline_payload = [
            {
                "path": finding.file_path,
                "line": finding.line_number,
                "side": "RIGHT",
                "body": format_inline_comment_body(finding),
            }
            for finding in plan.inline_findings
        ]

        payload: dict[str, Any] = {
            "body": summary_md,
            "event": "COMMENT",
            "comments": inline_payload,
        }
        if metadata.head_sha:
            payload["commit_id"] = metadata.head_sha

        headers = {
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "codeguard-ai/0.1.0",
        }
        if self._token:
            headers["Authorization"] = f"Bearer {self._token}"

        url = f"{self._api_url}/repos/{metadata.repo}/pulls/{metadata.pr_number}/reviews"
        try:
            with httpx.Client(timeout=self._timeout, transport=self._transport) as client:
                response = client.post(url, json=payload, headers=headers)
                response.raise_for_status()
                data = response.json()
        except httpx.HTTPError as exc:
            raise GitHubClientError(
                f"Failed to publish PR review to {metadata.repo}#{metadata.pr_number}: {exc}"
            ) from exc

        review_id = data.get("id")
        return PublishedReviewResult(
            posted=True,
            review_id=int(review_id) if isinstance(review_id, int) else None,
            inline_comments_count=len(plan.inline_findings),
            dropped_hallucinated_count=plan.dropped_hallucinated_count,
            summary_markdown=summary_md,
        )
