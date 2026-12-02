"""GitHub integration, diff parsing, and filtering for CodeGuard AI."""

from codeguard.github.client import GitHubClient, GitHubClientError, PRContext, PRMetadata
from codeguard.github.commands import (
    CommandExecutionResult,
    CommandName,
    ParsedPRCommand,
    handle_pr_command,
    load_pr_comment_event,
    parse_pr_command,
)
from codeguard.github.diff import DiffFile, DiffHunk, DiffLine, ParsedDiff, parse_unified_diff
from codeguard.github.filter import DEFAULT_EXCLUDED_PATTERNS, FilteredPRDiff, filter_pr_diff
from codeguard.github.publisher import (
    GitHubReviewPublisher,
    PublishedReviewResult,
    ValidatedReviewPlan,
    format_inline_comment_body,
    format_pr_summary_markdown,
    validate_findings_against_diff,
)

__all__ = [
    "CommandExecutionResult",
    "CommandName",
    "DEFAULT_EXCLUDED_PATTERNS",
    "DiffFile",
    "DiffHunk",
    "DiffLine",
    "FilteredPRDiff",
    "GitHubClient",
    "GitHubClientError",
    "GitHubReviewPublisher",
    "PRContext",
    "PRMetadata",
    "ParsedDiff",
    "ParsedPRCommand",
    "PublishedReviewResult",
    "ValidatedReviewPlan",
    "filter_pr_diff",
    "format_inline_comment_body",
    "format_pr_summary_markdown",
    "handle_pr_command",
    "load_pr_comment_event",
    "parse_pr_command",
    "parse_unified_diff",
    "validate_findings_against_diff",
]
