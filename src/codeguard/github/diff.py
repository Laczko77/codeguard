"""Unified diff parser with accurate old/new line number mapping."""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field

DiffFileStatus = Literal["added", "modified", "removed", "renamed"]
DiffLineKind = Literal["add", "del", "context"]

_DIFF_HEADER_RE = re.compile(r"^diff --git a/(.+?) b/(.+?)$")
_HUNK_HEADER_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@(.*)$")


class DiffLine(BaseModel):
    """A single line inside a unified diff hunk."""

    kind: DiffLineKind
    content: str
    old_line: int | None = None
    new_line: int | None = None


class DiffHunk(BaseModel):
    """A contiguous hunk of changes inside a file diff."""

    old_start: int
    old_count: int
    new_start: int
    new_count: int
    header: str = ""
    lines: list[DiffLine] = Field(default_factory=list)


class DiffFile(BaseModel):
    """Parsed diff representation for a single file."""

    old_path: str | None = None
    new_path: str | None = None
    status: DiffFileStatus = "modified"
    hunks: list[DiffHunk] = Field(default_factory=list)
    raw_patch: str = ""
    additions: int = 0
    deletions: int = 0
    is_binary: bool = False

    @property
    def path(self) -> str:
        """Return the most relevant repository path for this file."""
        return self.new_path or self.old_path or ""

    def changed_new_lines(self) -> set[int]:
        """Return the set of added line numbers in the new file version."""
        return {
            line.new_line
            for hunk in self.hunks
            for line in hunk.lines
            if line.kind == "add" and line.new_line is not None
        }

    def visible_new_lines(self) -> set[int]:
        """Return all new-file line numbers present in diff hunks (added or context)."""
        return {
            line.new_line
            for hunk in self.hunks
            for line in hunk.lines
            if line.new_line is not None
        }


class ParsedDiff(BaseModel):
    """Complete parsed representation of a Pull Request diff."""

    files: list[DiffFile] = Field(default_factory=list)

    @property
    def total_additions(self) -> int:
        """Total added lines across all parsed files."""
        return sum(f.additions for f in self.files)

    @property
    def total_deletions(self) -> int:
        """Total deleted lines across all parsed files."""
        return sum(f.deletions for f in self.files)

    @property
    def total_changed_lines(self) -> int:
        """Total added + deleted lines across all parsed files."""
        return self.total_additions + self.total_deletions


def _normalize_git_path(raw_path: str) -> str | None:
    stripped = raw_path.strip()
    if stripped == "/dev/null":
        return None
    if stripped.startswith(("a/", "b/")):
        return stripped[2:]
    return stripped


def parse_unified_diff(diff_text: str) -> ParsedDiff:
    """Parse a standard git unified diff string into structured file/hunk/line models."""
    if not diff_text.strip():
        return ParsedDiff()

    files: list[DiffFile] = []
    current_file: DiffFile | None = None
    current_hunk: DiffHunk | None = None
    raw_lines: list[str] = []
    old_cursor = 0
    new_cursor = 0

    def flush_file() -> None:
        nonlocal current_file, current_hunk, raw_lines
        if current_file is not None:
            current_file.raw_patch = "\n".join(raw_lines)
            files.append(current_file)
        current_file = None
        current_hunk = None
        raw_lines = []

    for line in diff_text.splitlines():
        header_match = _DIFF_HEADER_RE.match(line)
        if header_match:
            flush_file()
            current_file = DiffFile(
                old_path=header_match.group(1),
                new_path=header_match.group(2),
            )
            raw_lines = [line]
            continue

        if current_file is None:
            continue

        raw_lines.append(line)

        if line.startswith("new file mode"):
            current_file.status = "added"
            current_file.old_path = None
            continue
        if line.startswith("deleted file mode"):
            current_file.status = "removed"
            current_file.new_path = None
            continue
        if line.startswith("rename from "):
            current_file.status = "renamed"
            current_file.old_path = line.removeprefix("rename from ").strip()
            continue
        if line.startswith("rename to "):
            current_file.status = "renamed"
            current_file.new_path = line.removeprefix("rename to ").strip()
            continue
        if line.startswith("Binary files ") and line.endswith(" differ"):
            current_file.is_binary = True
            continue
        if line.startswith("--- ") and current_hunk is None:
            parsed_old = _normalize_git_path(line[4:])
            if parsed_old is None:
                current_file.status = "added"
            current_file.old_path = parsed_old
            continue
        if line.startswith("+++ ") and current_hunk is None:
            parsed_new = _normalize_git_path(line[4:])
            if parsed_new is None:
                current_file.status = "removed"
            current_file.new_path = parsed_new
            continue

        hunk_match = _HUNK_HEADER_RE.match(line)
        if hunk_match:
            old_start = int(hunk_match.group(1))
            old_count = int(hunk_match.group(2) or "1")
            new_start = int(hunk_match.group(3))
            new_count = int(hunk_match.group(4) or "1")
            current_hunk = DiffHunk(
                old_start=old_start,
                old_count=old_count,
                new_start=new_start,
                new_count=new_count,
                header=hunk_match.group(5).strip(),
            )
            current_file.hunks.append(current_hunk)
            old_cursor = old_start
            new_cursor = new_start
            continue

        if current_hunk is None:
            continue

        if line.startswith("+"):
            current_hunk.lines.append(
                DiffLine(
                    kind="add",
                    content=line[1:],
                    old_line=None,
                    new_line=new_cursor,
                )
            )
            new_cursor += 1
            current_file.additions += 1
        elif line.startswith("-"):
            current_hunk.lines.append(
                DiffLine(
                    kind="del",
                    content=line[1:],
                    old_line=old_cursor,
                    new_line=None,
                )
            )
            old_cursor += 1
            current_file.deletions += 1
        elif line.startswith(" "):
            current_hunk.lines.append(
                DiffLine(
                    kind="context",
                    content=line[1:],
                    old_line=old_cursor,
                    new_line=new_cursor,
                )
            )
            old_cursor += 1
            new_cursor += 1
        elif line.startswith("\\ No newline at end of file"):
            continue

    flush_file()
    return ParsedDiff(files=files)
