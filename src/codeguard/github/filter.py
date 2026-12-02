"""Diff pre-filtering for generated files, lockfiles, and large-PR cost protection."""

from __future__ import annotations

from collections.abc import Sequence
from fnmatch import fnmatch
from pathlib import PurePosixPath
from typing import Literal

from pydantic import BaseModel, Field

from codeguard.github.diff import DiffFile, ParsedDiff

ReviewMode = Literal["full", "summary_only"]

DEFAULT_EXCLUDED_PATTERNS: tuple[str, ...] = (
    "package-lock.json",
    "yarn.lock",
    "pnpm-lock.yaml",
    "poetry.lock",
    "uv.lock",
    "Pipfile.lock",
    "Cargo.lock",
    "composer.lock",
    "Gemfile.lock",
    "packages.lock.json",
    "*.lock",
    "dist/**",
    "build/**",
    "out/**",
    "bin/**",
    "obj/**",
    "node_modules/**",
    "vendor/**",
    ".venv/**",
    "venv/**",
    "__pycache__/**",
    "*.min.js",
    "*.min.css",
    "*.bundle.js",
    "*.map",
    "*.pb.go",
    "*.g.cs",
    "*.designer.cs",
    "*.generated.*",
)


class FilteredPRDiff(BaseModel):
    """Result of filtering generated/binary files and applying size thresholds."""

    files: list[DiffFile] = Field(default_factory=list)
    excluded_files: list[str] = Field(default_factory=list)
    total_changed_lines: int = 0
    review_mode: ReviewMode = "full"
    mode_reason: str | None = None


def _matches_pattern(posix_path: str, pattern: str) -> bool:
    """Match a normalized POSIX path against glob or directory-prefix patterns."""
    normalized = posix_path.lstrip("./")
    path_obj = PurePosixPath(normalized)

    if pattern.endswith("/**"):
        prefix_dir = pattern[:-3].strip("/")
        return prefix_dir in path_obj.parts[:-1] or normalized.startswith(f"{prefix_dir}/")

    if "/" in pattern:
        return fnmatch(normalized, pattern)

    return fnmatch(path_obj.name, pattern) or fnmatch(normalized, pattern)


def is_excluded_path(path: str, patterns: Sequence[str]) -> bool:
    """Return True if a file path matches any excluded pattern."""
    if not path:
        return True
    normalized = path.replace("\\", "/")
    return any(_matches_pattern(normalized, pat) for pat in patterns)


def filter_pr_diff(
    parsed_diff: ParsedDiff,
    *,
    max_lines_for_inline: int = 1000,
    extra_exclude_patterns: Sequence[str] | None = None,
) -> FilteredPRDiff:
    """Filter generated/binary files and switch large PRs (> threshold) to summary-only mode."""
    patterns: tuple[str, ...] = DEFAULT_EXCLUDED_PATTERNS + tuple(extra_exclude_patterns or ())

    kept_files: list[DiffFile] = []
    excluded_files: list[str] = []

    for diff_file in parsed_diff.files:
        path = diff_file.path
        if diff_file.is_binary or is_excluded_path(path, patterns):
            excluded_files.append(path)
            continue
        kept_files.append(diff_file)

    total_changed_lines = sum(f.additions + f.deletions for f in kept_files)

    if total_changed_lines > max_lines_for_inline:
        return FilteredPRDiff(
            files=kept_files,
            excluded_files=excluded_files,
            total_changed_lines=total_changed_lines,
            review_mode="summary_only",
            mode_reason=(
                f"Changed lines ({total_changed_lines}) exceed inline threshold "
                f"({max_lines_for_inline}); switched to summary-only mode."
            ),
        )

    return FilteredPRDiff(
        files=kept_files,
        excluded_files=excluded_files,
        total_changed_lines=total_changed_lines,
        review_mode="full",
        mode_reason=None,
    )
