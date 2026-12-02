"""Sanitization pipeline combining secret/PII redaction and prompt-injection guards."""

from __future__ import annotations

from pydantic import BaseModel, Field

from codeguard.github.filter import FilteredPRDiff
from codeguard.safety.injection import InjectionFinding, wrap_untrusted_diff, wrap_untrusted_text
from codeguard.safety.secrets import redact_secrets_and_pii


class SanitizedDiffFile(BaseModel):
    """A diff file whose patch has been secret-redacted and injection-guarded."""

    path: str
    status: str
    additions: int
    deletions: int
    wrapped_patch_xml: str
    sanitized_patch: str
    secrets_redacted: int = 0
    pii_redacted: int = 0
    injection_findings: list[InjectionFinding] = Field(default_factory=list)


class SanitizedPRPayload(BaseModel):
    """Complete safety-checked PR payload ready for downstream LLM agents."""

    wrapped_title_xml: str
    wrapped_body_xml: str
    files: list[SanitizedDiffFile] = Field(default_factory=list)
    total_secrets_redacted: int = 0
    total_pii_redacted: int = 0
    total_injection_attempts: int = 0


def sanitize_filtered_diff(
    *,
    title: str,
    body: str,
    filtered_diff: FilteredPRDiff,
    use_gitleaks: bool = True,
) -> SanitizedPRPayload:
    """Run secret/PII redaction and XML prompt-injection isolation over PR metadata and diffs."""
    title_redacted = redact_secrets_and_pii(title, use_gitleaks=use_gitleaks)
    body_redacted = redact_secrets_and_pii(body, use_gitleaks=use_gitleaks)

    wrapped_title = wrap_untrusted_text("untrusted_pr_title", title_redacted.sanitized_text)
    wrapped_body = wrap_untrusted_text("untrusted_pr_description", body_redacted.sanitized_text)

    total_secrets = title_redacted.secrets_count + body_redacted.secrets_count
    total_pii = title_redacted.pii_count + body_redacted.pii_count
    total_injections = len(wrapped_title.findings) + len(wrapped_body.findings)
    if wrapped_title.had_tag_breakout:
        total_injections += 1
    if wrapped_body.had_tag_breakout:
        total_injections += 1

    sanitized_files: list[SanitizedDiffFile] = []
    for diff_file in filtered_diff.files:
        redaction = redact_secrets_and_pii(diff_file.raw_patch, use_gitleaks=use_gitleaks)
        wrapped = wrap_untrusted_diff(redaction.sanitized_text)

        file_injections = len(wrapped.findings) + (1 if wrapped.had_tag_breakout else 0)
        total_secrets += redaction.secrets_count
        total_pii += redaction.pii_count
        total_injections += file_injections

        sanitized_files.append(
            SanitizedDiffFile(
                path=diff_file.path,
                status=diff_file.status,
                additions=diff_file.additions,
                deletions=diff_file.deletions,
                wrapped_patch_xml=wrapped.wrapped_xml,
                sanitized_patch=wrapped.sanitized_inner,
                secrets_redacted=redaction.secrets_count,
                pii_redacted=redaction.pii_count,
                injection_findings=wrapped.findings,
            )
        )

    return SanitizedPRPayload(
        wrapped_title_xml=wrapped_title.wrapped_xml,
        wrapped_body_xml=wrapped_body.wrapped_xml,
        files=sanitized_files,
        total_secrets_redacted=total_secrets,
        total_pii_redacted=total_pii,
        total_injection_attempts=total_injections,
    )
