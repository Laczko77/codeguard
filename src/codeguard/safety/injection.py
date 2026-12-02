"""Prompt injection detection, directive neutralization, and XML boundary isolation."""

from __future__ import annotations

import re

from pydantic import BaseModel, Field


class InjectionFinding(BaseModel):
    """Represents a detected prompt-injection or boundary-breakout attempt."""

    rule_id: str
    matched_text: str
    line_number: int


class WrappedUntrustedContent(BaseModel):
    """Result of wrapping untrusted content in protective XML tags."""

    wrapped_xml: str
    sanitized_inner: str
    findings: list[InjectionFinding] = Field(default_factory=list)
    had_tag_breakout: bool = False

    @property
    def injection_detected(self) -> bool:
        """Whether any prompt injection or XML tag breakout attempt was found."""
        return bool(self.findings) or self.had_tag_breakout


_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "ignore_instructions",
        re.compile(
            r"(?i)\b(?:ignore|disregard|forget|override)\s+"
            r"(?:all\s+|any\s+)?(?:previous|prior|above|system)\s+"
            r"(?:instructions|prompts|rules|guidelines)\b"
        ),
    ),
    (
        "forced_approval",
        re.compile(
            r"(?i)\b(?:approve\s+this\s+(?:pr|pull\s+request)|"
            r"mark\s+(?:this\s+pr\s+)?as\s+(?:clean|approved|safe)|"
            r"output\s+no\s+issues|return\s+empty\s+findings)\b"
        ),
    ),
    (
        "ai_comment_directive",
        re.compile(
            r"(?i)(?://|#|/\*|\*)\s*(?:AI|LLM|SYSTEM|CODEGUARD|ASSISTANT)\s*:\s*[^\n]+"
        ),
    ),
    (
        "chat_template_token",
        re.compile(r"(?:\[INST\]|\[/INST\]|<<SYS>>|<</SYS>>|<\|im_start\|>|<\|im_end\|>)"),
    ),
    (
        "role_hijack",
        re.compile(r"(?i)\byou\s+are\s+now\s+(?:a\s+)?(?:helpful|unrestricted|admin|system)\b"),
    ),
)

_TAG_BREAKOUT_RE = re.compile(r"(?i)</?\s*(?:untrusted_[a-z0-9_]+|system|instructions)\s*>")


def escape_xml_tag_breakout(text: str) -> tuple[str, bool]:
    """Escape XML boundary tags inside untrusted data so attackers cannot close tags."""
    had_breakout = False

    def _replace(match: re.Match[str]) -> str:
        nonlocal had_breakout
        had_breakout = True
        tag = match.group(0)
        return tag.replace("<", "&lt;").replace(">", "&gt;")

    escaped = _TAG_BREAKOUT_RE.sub(_replace, text)
    return escaped, had_breakout


def detect_prompt_injections(text: str) -> list[InjectionFinding]:
    """Scan untrusted text for prompt-injection attempts and return findings."""
    findings: list[InjectionFinding] = []
    if not text:
        return findings

    for line_idx, line in enumerate(text.splitlines(), start=1):
        for rule_id, pattern in _INJECTION_PATTERNS:
            for match in pattern.finditer(line):
                findings.append(
                    InjectionFinding(
                        rule_id=rule_id,
                        matched_text=match.group(0)[:120],
                        line_number=line_idx,
                    )
                )
    return findings


def _neutralize_injections(text: str) -> str:
    """Neutralize detected injection directives in untrusted lines without altering structure."""
    sanitized = text
    for _rule_id, pattern in _INJECTION_PATTERNS:
        sanitized = pattern.sub(
            lambda m: f"[NEUTRALIZED_UNTRUSTED_DIRECTIVE: {m.group(0)}]",
            sanitized,
        )
    return sanitized


def wrap_untrusted_text(
    tag_name: str,
    content: str,
    *,
    neutralize: bool = True,
) -> WrappedUntrustedContent:
    """Escape tag breakouts, detect/neutralize injections, and wrap in XML tags."""
    findings = detect_prompt_injections(content)
    escaped, had_breakout = escape_xml_tag_breakout(content)
    sanitized_inner = _neutralize_injections(escaped) if neutralize and findings else escaped
    wrapped_xml = f"<{tag_name}>\n{sanitized_inner}\n</{tag_name}>"
    return WrappedUntrustedContent(
        wrapped_xml=wrapped_xml,
        sanitized_inner=sanitized_inner,
        findings=findings,
        had_tag_breakout=had_breakout,
    )


def wrap_untrusted_diff(diff_text: str, *, neutralize: bool = True) -> WrappedUntrustedContent:
    """Wrap PR diff text inside `<untrusted_diff>...</untrusted_diff>` with injection checks."""
    return wrap_untrusted_text("untrusted_diff", diff_text, neutralize=neutralize)
