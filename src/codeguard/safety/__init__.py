"""Safety guardrails: secret/PII redaction and prompt-injection protection."""

from codeguard.safety.injection import (
    InjectionFinding,
    WrappedUntrustedContent,
    detect_prompt_injections,
    escape_xml_tag_breakout,
    wrap_untrusted_diff,
    wrap_untrusted_text,
)
from codeguard.safety.sanitizer import (
    SanitizedDiffFile,
    SanitizedPRPayload,
    sanitize_filtered_diff,
)
from codeguard.safety.secrets import (
    RedactionMatch,
    RedactionResult,
    redact_secrets_and_pii,
)

__all__ = [
    "InjectionFinding",
    "RedactionMatch",
    "RedactionResult",
    "SanitizedDiffFile",
    "SanitizedPRPayload",
    "WrappedUntrustedContent",
    "detect_prompt_injections",
    "escape_xml_tag_breakout",
    "redact_secrets_and_pii",
    "sanitize_filtered_diff",
    "wrap_untrusted_diff",
    "wrap_untrusted_text",
]
