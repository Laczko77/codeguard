"""Prompt context compression utilities to reduce token usage and latency (CG-301)."""

from __future__ import annotations

from pydantic import BaseModel

from codeguard.safety.sanitizer import SanitizedDiffFile


class CompressionStats(BaseModel):
    """Metrics describing token/character reduction from prompt compression."""

    original_chars: int
    compressed_chars: int

    @property
    def saved_ratio(self) -> float:
        """Fraction of characters saved (0.0 to 1.0)."""
        if self.original_chars <= 0:
            return 0.0
        return round(
            max(0.0, (self.original_chars - self.compressed_chars) / self.original_chars),
            4,
        )


def compress_text_context(text: str, *, max_chars: int = 8000) -> str:
    """Trim redundant blank lines and truncate oversized context while keeping head/tail."""
    if not text:
        return text

    collapsed_lines: list[str] = []
    prev_blank = False
    for line in text.splitlines():
        stripped = line.rstrip()
        is_blank = stripped == ""
        if is_blank and prev_blank:
            continue
        collapsed_lines.append(stripped)
        prev_blank = is_blank

    cleaned = "\n".join(collapsed_lines)
    if len(cleaned) <= max_chars:
        return cleaned

    head_len = int(max_chars * 0.7)
    tail_len = max(0, max_chars - head_len - 40)
    return (
        cleaned[:head_len]
        + "\n...[compressed middle context]...\n"
        + (cleaned[-tail_len:] if tail_len else "")
    )


def compress_sanitized_files(
    files: list[SanitizedDiffFile],
    *,
    max_total_chars: int = 24_000,
) -> tuple[list[SanitizedDiffFile], CompressionStats]:
    """Compress PR file patches proportionally when total payload exceeds `max_total_chars`."""
    original_chars = sum(len(f.wrapped_patch_xml) for f in files)
    if not files or original_chars <= max_total_chars:
        return files, CompressionStats(
            original_chars=original_chars, compressed_chars=original_chars
        )

    per_file_budget = max(800, max_total_chars // len(files))
    compressed_files: list[SanitizedDiffFile] = []
    for f in files:
        if len(f.wrapped_patch_xml) <= per_file_budget:
            compressed_files.append(f)
            continue

        # Keep diff headers and changed (+/-) lines with minimal padding
        important_lines = [
            line
            for line in f.sanitized_patch.splitlines()
            if line.startswith(("diff ", "--- ", "+++ ", "@@ ", "+", "-"))
        ]
        comp_inner = compress_text_context(
            "\n".join(important_lines) or f.sanitized_patch,
            max_chars=max(400, per_file_budget - 40),
        )
        compressed_files.append(
            f.model_copy(
                update={
                    "sanitized_patch": comp_inner,
                    "wrapped_patch_xml": f"<untrusted_diff>\n{comp_inner}\n</untrusted_diff>",
                }
            )
        )

    compressed_chars = sum(len(f.wrapped_patch_xml) for f in compressed_files)
    return compressed_files, CompressionStats(
        original_chars=original_chars,
        compressed_chars=compressed_chars,
    )
