"""Deterministic Secret & PII scanner and redactor (runs before any LLM call)."""

from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
from collections import Counter
from typing import Literal

from pydantic import BaseModel, Field

RedactionKind = Literal["secret", "pii"]

SECRET_TOKEN = "[REDACTED_SECRET]"
PII_TOKEN = "[REDACTED_PII]"


class RedactionMatch(BaseModel):
    """Metadata describing a redacted secret or PII occurrence (never stores raw value)."""

    kind: RedactionKind
    rule_id: str
    start: int
    end: int


class RedactionResult(BaseModel):
    """Sanitized text and summary counts of redacted items."""

    sanitized_text: str
    matches: list[RedactionMatch] = Field(default_factory=list)
    used_gitleaks: bool = False

    @property
    def secrets_count(self) -> int:
        """Number of secret redactions applied."""
        return sum(1 for m in self.matches if m.kind == "secret")

    @property
    def pii_count(self) -> int:
        """Number of PII redactions applied."""
        return sum(1 for m in self.matches if m.kind == "pii")


# Ordered from most specific/multi-line to general assignments.
_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "private_key_block",
        re.compile(
            r"-----BEGIN (?:[A-Z0-9 ]+ )?PRIVATE KEY-----"
            r"[\s\S]*?"
            r"-----END (?:[A-Z0-9 ]+ )?PRIVATE KEY-----"
        ),
    ),
    ("aws_access_key", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    (
        "github_token",
        re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})\b"),
    ),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b")),
    ("groq_api_key", re.compile(r"\bgsk_[A-Za-z0-9]{20,}\b")),
    ("slack_token", re.compile(r"\bxox[baprs]-[0-9A-Za-z-]{10,}\b")),
    ("stripe_key", re.compile(r"\b[sr]k_(?:live|test)_[0-9A-Za-z]{16,}\b")),
    ("openai_like_key", re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_-]{20,}\b")),
    (
        "jwt_token",
        re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b"),
    ),
    (
        "connection_string_credentials",
        re.compile(
            r"\b(?:postgres(?:ql)?|mysql|mongodb(?:\+srv)?|redis|amqp|https?)://"
            r"[^\s:/@\"'`]+:[^\s/@\"'`]+@"
        ),
    ),
    (
        "bearer_token",
        re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]{16,}\b"),
    ),
    (
        "secret_assignment",
        re.compile(
            r"(?i)\b(?:api[_-]?key|secret[_-]?key|access[_-]?token|auth[_-]?token|"
            r"client[_-]?secret|private[_-]?key|db[_-]?pass(?:word)?|password|passwd|pwd|"
            r"token|secret)\b"
            r"\s*[:=]\s*(['\"`])([^'\"`\n]{6,})\1"
        ),
    ),
)

_PII_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "email_address",
        re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    ),
    (
        "us_ssn",
        re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    ),
    (
        "pii_assignment",
        re.compile(
            r"(?i)\b(?:phone_number|mobile_number|home_address|tax_id|ssn)\b"
            r"\s*[:=]\s*(['\"])([^'\"\n]{5,})\1"
        ),
    ),
)

_HIGH_ENTROPY_ASSIGNMENT_RE = re.compile(
    r"(?i)\b[A-Za-z0-9_]*(?:key|secret|token|credential|auth|hash|salt)[A-Za-z0-9_]*\b"
    r"\s*[:=]\s*(['\"])([A-Za-z0-9+/=_-]{20,})\1"
)


def shannon_entropy(value: str) -> float:
    """Compute Shannon entropy (bits/char) of a string."""
    if not value:
        return 0.0
    counts = Counter(value)
    length = len(value)
    return -sum((count / length) * math.log2(count / length) for count in counts.values())


def _run_gitleaks_stdin(text: str) -> list[str]:
    """Run Gitleaks on stdin if the binary is installed; return detected raw secrets."""
    if shutil.which("gitleaks") is None or not text.strip():
        return []
    try:
        proc = subprocess.run(
            ["gitleaks", "stdin", "--no-banner", "--report-format", "json", "--report-path", "-"],
            input=text,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return []

    if proc.returncode not in (0, 1) or not proc.stdout.strip():
        return []

    try:
        findings = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return []

    if not isinstance(findings, list):
        return []

    secrets: list[str] = []
    for item in findings:
        if isinstance(item, dict) and isinstance(item.get("Secret"), str) and item["Secret"]:
            secrets.append(item["Secret"])
    return secrets


def _apply_span_replacements(
    text: str,
    spans: list[tuple[int, int, RedactionKind, str]],
) -> tuple[str, list[RedactionMatch]]:
    """Merge overlapping spans and replace each span with its corresponding redaction token."""
    if not spans:
        return text, []

    sorted_spans = sorted(spans, key=lambda item: (item[0], -(item[1] - item[0])))
    merged: list[tuple[int, int, RedactionKind, str]] = []
    for start, end, kind, rule_id in sorted_spans:
        if start >= end:
            continue
        if merged and start < merged[-1][1]:
            prev_start, prev_end, prev_kind, prev_rule = merged[-1]
            # Prefer secret over pii if overlapping, and extend end bound.
            chosen_kind: RedactionKind = (
                "secret" if prev_kind == "secret" or kind == "secret" else "pii"
            )
            merged[-1] = (prev_start, max(prev_end, end), chosen_kind, prev_rule)
        else:
            merged.append((start, end, kind, rule_id))

    chunks: list[str] = []
    matches: list[RedactionMatch] = []
    cursor = 0
    for start, end, kind, rule_id in merged:
        chunks.append(text[cursor:start])
        token = SECRET_TOKEN if kind == "secret" else PII_TOKEN
        chunks.append(token)
        matches.append(RedactionMatch(kind=kind, rule_id=rule_id, start=start, end=end))
        cursor = end
    chunks.append(text[cursor:])
    return "".join(chunks), matches


def redact_secrets_and_pii(text: str, *, use_gitleaks: bool = True) -> RedactionResult:
    """Detect and mask secrets and PII in text before sending anything to an LLM."""
    if not text:
        return RedactionResult(sanitized_text=text)

    spans: list[tuple[int, int, RedactionKind, str]] = []

    used_gitleaks = False
    if use_gitleaks:
        gitleaks_secrets = _run_gitleaks_stdin(text)
        if gitleaks_secrets:
            used_gitleaks = True
            for secret_val in gitleaks_secrets:
                idx = 0
                while True:
                    found = text.find(secret_val, idx)
                    if found == -1:
                        break
                    spans.append((found, found + len(secret_val), "secret", "gitleaks"))
                    idx = found + len(secret_val)

    for rule_id, pattern in _SECRET_PATTERNS:
        for match in pattern.finditer(text):
            if rule_id == "secret_assignment":
                val = match.group(2)
                if SECRET_TOKEN in val or PII_TOKEN in val:
                    continue
                spans.append((match.start(2), match.end(2), "secret", rule_id))
            elif rule_id == "connection_string_credentials":
                # Keep scheme (e.g. postgres://) and '@' while masking user:password.
                full = match.group(0)
                scheme_end = full.find("://") + 3
                spans.append(
                    (match.start() + scheme_end, match.end() - 1, "secret", rule_id)
                )
            else:
                spans.append((match.start(), match.end(), "secret", rule_id))

    for match in _HIGH_ENTROPY_ASSIGNMENT_RE.finditer(text):
        candidate = match.group(2)
        if SECRET_TOKEN in candidate or PII_TOKEN in candidate:
            continue
        if shannon_entropy(candidate) >= 3.6:
            spans.append((match.start(2), match.end(2), "secret", "high_entropy_secret"))

    for rule_id, pattern in _PII_PATTERNS:
        for match in pattern.finditer(text):
            if rule_id == "pii_assignment":
                val = match.group(2)
                if SECRET_TOKEN in val or PII_TOKEN in val:
                    continue
                spans.append((match.start(2), match.end(2), "pii", rule_id))
            else:
                spans.append((match.start(), match.end(), "pii", rule_id))

    sanitized_text, matches = _apply_span_replacements(text, spans)
    return RedactionResult(
        sanitized_text=sanitized_text,
        matches=matches,
        used_gitleaks=used_gitleaks,
    )
