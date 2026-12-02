"""Fail-open execution runner for CodeGuard PR review pipelines."""

from __future__ import annotations

import logging
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Literal

import httpx
from pydantic import BaseModel

from codeguard.agents.graph import MultiAgentReviewOrchestrator
from codeguard.agents.mvp_reviewer import MVPReviewAgent, MVPReviewResult
from codeguard.agents.schemas import PRReviewOutput
from codeguard.agents.tools import ToolContext
from codeguard.config import Settings
from codeguard.github.client import (
    SUPPORTED_PR_ACTIONS,
    GitHubClient,
    PRMetadata,
    load_local_git_diff,
    load_pr_event,
)
from codeguard.github.diff import parse_unified_diff
from codeguard.github.filter import FilteredPRDiff, ReviewMode, filter_pr_diff
from codeguard.github.publisher import GitHubReviewPublisher, PublishedReviewResult
from codeguard.llm.router import FreeTierLLMRouter
from codeguard.observability.tracing import ReviewTracer, TraceRecord
from codeguard.repo_config import RepoConfig, load_repo_config
from codeguard.safety.sanitizer import SanitizedPRPayload, sanitize_filtered_diff

logger = logging.getLogger(__name__)

ReviewStatus = Literal["completed", "skipped", "fail_open", "error"]
PipelineHook = Callable[[PRMetadata, FilteredPRDiff], None]


class ReviewRunResult(BaseModel):
    """Outcome of a single CodeGuard PR review execution."""

    status: ReviewStatus
    exit_code: int = 0
    repo: str | None = None
    pr_number: int | None = None
    review_mode: ReviewMode | None = None
    kept_files: int = 0
    excluded_files: int = 0
    total_changed_lines: int = 0
    secrets_redacted: int = 0
    pii_redacted: int = 0
    injection_attempts: int = 0
    warning: str | None = None
    trace_id: str | None = None
    trace_sent: bool = False
    filtered_diff: FilteredPRDiff | None = None
    sanitized_payload: SanitizedPRPayload | None = None
    review_result: MVPReviewResult | None = None
    published_review: PublishedReviewResult | None = None


def _resolve_pr_inputs(
    *,
    settings: Settings,
    event_path: Path | str | None,
    repo: str | None,
    pr_number: int | None,
    diff_file: Path | str | None,
    transport: httpx.BaseTransport | None,
) -> tuple[PRMetadata, str, bool]:
    """Resolve PR metadata and raw unified diff text; returns (metadata, raw_diff, should_skip)."""
    event_meta = load_pr_event(event_path) if event_path else None

    if event_meta is not None and event_meta.action not in SUPPORTED_PR_ACTIONS:
        return event_meta, "", True

    resolved_repo = repo or (event_meta.repo if event_meta else "local/repository")
    resolved_pr = pr_number or (event_meta.pr_number if event_meta else 0)

    if diff_file is not None:
        raw_diff = Path(diff_file).read_text(encoding="utf-8")
        metadata = event_meta or PRMetadata(repo=resolved_repo, pr_number=resolved_pr)
        return metadata, raw_diff, False

    if resolved_pr <= 0 or resolved_repo == "local/repository":
        raise ValueError(
            "Provide either --diff-file, --event-path, or both --repo and --pr."
        )

    token = settings.github_token.get_secret_value() if settings.github_token else None
    if token or transport is not None:
        with GitHubClient(
            token=token,
            api_url=settings.github_api_url,
            transport=transport,
        ) as client:
            context = client.fetch_pr_context(
                resolved_repo,
                resolved_pr,
                event_metadata=event_meta,
            )
            return context.metadata, context.raw_diff, False

    if event_meta is not None and event_meta.base_sha and event_meta.head_sha:
        raw_diff = load_local_git_diff(event_meta.base_sha, event_meta.head_sha)
        return event_meta, raw_diff, False

    raise ValueError(
        "GitHub token is missing and local base/head SHAs are unavailable to compute diff."
    )


def _apply_repo_config(
    output: PRReviewOutput,
    repo_cfg: RepoConfig,
) -> PRReviewOutput:
    """Apply `.codeguard.yaml` severity floor, comment cap, and doc-sync toggle."""
    kept_findings = [
        f
        for f in output.findings
        if repo_cfg.allows_severity(f.severity)
        and not any(rule.lower() in f.issue_description.lower() for rule in repo_cfg.ignore_rules)
    ][: repo_cfg.max_comments]
    kept_drifts = output.doc_drifts if repo_cfg.doc_sync_enabled else []
    return PRReviewOutput(
        summary=output.summary,
        risk_level=output.risk_level,
        findings=kept_findings,
        doc_drifts=kept_drifts,
    )


def run_pr_review(
    *,
    settings: Settings,
    event_path: Path | str | None = None,
    repo: str | None = None,
    pr_number: int | None = None,
    diff_file: Path | str | None = None,
    dry_run: bool = False,
    transport: httpx.BaseTransport | None = None,
    pipeline_hook: PipelineHook | None = None,
    llm_router: FreeTierLLMRouter | None = None,
    tool_context: ToolContext | None = None,
    tracer: ReviewTracer | None = None,
    repo_config: RepoConfig | None = None,
) -> ReviewRunResult:
    """Run PR diff ingestion, safety guardrails, MVP/Multi-Agent review, publish, and trace."""
    active_tracer = tracer or ReviewTracer.from_settings(settings)
    trace_id = str(uuid.uuid4())
    try:
        metadata, raw_diff, should_skip = _resolve_pr_inputs(
            settings=settings,
            event_path=event_path,
            repo=repo,
            pr_number=pr_number,
            diff_file=diff_file,
            transport=transport,
        )

        if should_skip:
            return ReviewRunResult(
                status="skipped",
                exit_code=0,
                repo=metadata.repo,
                pr_number=metadata.pr_number,
                warning=f"Skipped unsupported PR action '{metadata.action}'.",
            )

        cfg_warning: str | None = None
        if repo_config is not None:
            active_repo_cfg = repo_config
        else:
            repo_root_for_cfg = tool_context.repo_root if tool_context else None
            active_repo_cfg, cfg_warning = load_repo_config(repo_root_for_cfg)

        effective_settings = settings
        if active_repo_cfg.max_comments != settings.max_comments_per_pr or (
            active_repo_cfg.min_severity == "NIT" and not settings.enable_nit_comments
        ):
            effective_settings = settings.model_copy(
                update={
                    "max_comments_per_pr": active_repo_cfg.max_comments,
                    "enable_nit_comments": (
                        settings.enable_nit_comments or active_repo_cfg.min_severity == "NIT"
                    ),
                }
            )

        parsed_diff = parse_unified_diff(raw_diff)
        filtered = filter_pr_diff(
            parsed_diff,
            max_lines_for_inline=effective_settings.max_pr_lines_for_inline,
            extra_exclude_patterns=active_repo_cfg.exclude_paths,
        )
        rules_suffix = (
            "\n\nCustom Repository Rules:\n"
            + "\n".join(f"- {r}" for r in active_repo_cfg.custom_rules)
            if active_repo_cfg.custom_rules
            else ""
        )
        sanitized = sanitize_filtered_diff(
            title=metadata.title,
            body=metadata.body + rules_suffix,
            filtered_diff=filtered,
        )

        if pipeline_hook is not None:
            pipeline_hook(metadata, filtered)

        review_result: MVPReviewResult | None = None
        published_review: PublishedReviewResult | None = None
        warning = cfg_warning or filtered.mode_reason
        router = llm_router or FreeTierLLMRouter.from_settings(effective_settings)
        if router.has_routes() and sanitized.files:
            if effective_settings.agent_architecture == "multi_agent":
                orchestrator = MultiAgentReviewOrchestrator(
                    settings=effective_settings,
                    llm_router=router,
                    tool_context=tool_context,
                )
                review_result = orchestrator.review(
                    metadata=metadata,
                    sanitized_payload=sanitized,
                    review_mode=filtered.review_mode,
                )
            else:
                agent = MVPReviewAgent(
                    settings=effective_settings,
                    llm_router=router,
                    tool_context=tool_context,
                )
                review_result = agent.review(
                    metadata=metadata,
                    sanitized_payload=sanitized,
                    review_mode=filtered.review_mode,
                )
            review_result.review_output = _apply_repo_config(
                review_result.review_output, active_repo_cfg
            )

            token = (
                effective_settings.github_token.get_secret_value()
                if effective_settings.github_token
                else None
            )
            publisher = GitHubReviewPublisher(
                token=token,
                api_url=effective_settings.github_api_url,
                transport=transport,
            )
            published_review = publisher.publish(
                metadata=metadata,
                filtered_diff=filtered,
                review_output=review_result.review_output,
                provider=review_result.provider,
                model=review_result.model,
                secrets_redacted=sanitized.total_secrets_redacted,
                pii_redacted=sanitized.total_pii_redacted,
                trace_id=trace_id,
                dry_run=dry_run,
            )
        elif not router.has_routes() and warning is None:
            warning = "No LLM credentials configured; skipped AI review generation."

        trace_record = TraceRecord(
            trace_id=trace_id,
            repo=metadata.repo,
            pr_number=metadata.pr_number,
            status="completed",
            review_mode=filtered.review_mode,
            architecture=review_result.architecture if review_result else None,
            agent_trace=review_result.agent_trace if review_result else [],
            prompt_version=review_result.prompt_version if review_result else None,
            provider=review_result.provider if review_result else None,
            model=review_result.model if review_result else None,
            iterations=review_result.iterations if review_result else 0,
            tool_calls_executed=review_result.tool_calls_executed if review_result else [],
            prompt_tokens=review_result.prompt_tokens if review_result else 0,
            completion_tokens=review_result.completion_tokens if review_result else 0,
            total_tokens=review_result.total_tokens if review_result else 0,
            latency_ms=review_result.latency_ms if review_result else 0.0,
            secrets_redacted=sanitized.total_secrets_redacted,
            pii_redacted=sanitized.total_pii_redacted,
            injection_attempts=sanitized.total_injection_attempts,
            findings_count=(
                len(review_result.review_output.findings) if review_result else 0
            ),
            inline_comments_posted=(
                published_review.inline_comments_count if published_review else 0
            ),
            dropped_hallucinated_count=(
                published_review.dropped_hallucinated_count if published_review else 0
            ),
            doc_drifts_count=(
                len(review_result.review_output.doc_drifts) if review_result else 0
            ),
            masked_summary_preview=(
                review_result.review_output.summary if review_result else ""
            ),
        )
        trace_res = active_tracer.record(trace_record)

        return ReviewRunResult(
            status="completed",
            exit_code=0,
            repo=metadata.repo,
            pr_number=metadata.pr_number,
            review_mode=filtered.review_mode,
            kept_files=len(filtered.files),
            excluded_files=len(filtered.excluded_files),
            total_changed_lines=filtered.total_changed_lines,
            secrets_redacted=sanitized.total_secrets_redacted,
            pii_redacted=sanitized.total_pii_redacted,
            injection_attempts=sanitized.total_injection_attempts,
            warning=warning,
            trace_id=trace_res.trace_id,
            trace_sent=trace_res.sent,
            filtered_diff=filtered,
            sanitized_payload=sanitized,
            review_result=review_result,
            published_review=published_review,
        )
    except Exception as exc:
        logger.warning("CodeGuard review encountered an error: %s", exc)
        status: ReviewStatus = "fail_open" if settings.fail_open else "error"
        trace_res = active_tracer.record(
            TraceRecord(
                repo=repo or "unknown",
                pr_number=pr_number or 0,
                status=status,
                masked_summary_preview=str(exc),
            )
        )
        if settings.fail_open:
            return ReviewRunResult(
                status="fail_open",
                exit_code=0,
                repo=repo,
                pr_number=pr_number,
                trace_id=trace_res.trace_id,
                trace_sent=trace_res.sent,
                warning=f"CodeGuard fail-open triggered (CI not blocked): {exc}",
            )
        return ReviewRunResult(
            status="error",
            exit_code=1,
            repo=repo,
            pr_number=pr_number,
            trace_id=trace_res.trace_id,
            trace_sent=trace_res.sent,
            warning=str(exc),
        )
