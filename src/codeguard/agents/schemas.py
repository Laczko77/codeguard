"""Pydantic structured output schemas and deterministic finding filters (PRD 5.3)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Severity = Literal["CRITICAL", "HIGH", "MEDIUM", "NIT"]
FindingCategory = Literal[
    "security",
    "logic",
    "concurrency",
    "performance",
    "maintainability",
    "style",
    "doc_drift",
]
RiskLevel = Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"]

_SEVERITY_RANK: dict[Severity, int] = {
    "CRITICAL": 4,
    "HIGH": 3,
    "MEDIUM": 2,
    "NIT": 1,
}


class ReviewFinding(BaseModel):
    """Single code/security issue reported by a CodeGuard review agent."""

    file_path: str = Field(min_length=1)
    line_number: int = Field(ge=1)
    severity: Severity
    category: FindingCategory
    issue_description: str = Field(min_length=5)
    evidence_quote: str = Field(min_length=1)
    suggested_fix: str = ""
    confidence_score: float = Field(ge=0.0, le=1.0)


class DocDriftItem(BaseModel):
    """Documentation discrepancy triggered by code changes."""

    doc_path: str = Field(min_length=1)
    related_code_path: str = Field(min_length=1)
    drift_description: str = Field(min_length=5)
    suggested_update: str = ""
    confidence_score: float = Field(ge=0.0, le=1.0)


class PRReviewOutput(BaseModel):
    """Validated structured JSON output produced by the review agent."""

    summary: str = Field(min_length=1)
    risk_level: RiskLevel = "LOW"
    findings: list[ReviewFinding] = Field(default_factory=list)
    doc_drifts: list[DocDriftItem] = Field(default_factory=list)


def validate_and_filter_review_output(
    output: PRReviewOutput,
    *,
    confidence_threshold: float = 0.75,
    enable_nit: bool = False,
    max_comments: int = 5,
) -> PRReviewOutput:
    """Enforce confidence threshold, NIT suppression, evidence presence, and comment cap."""
    filtered_findings: list[ReviewFinding] = []
    for finding in output.findings:
        if finding.confidence_score < confidence_threshold:
            continue
        if not finding.evidence_quote.strip():
            continue
        if finding.severity == "NIT" and not enable_nit:
            continue
        filtered_findings.append(finding)

    filtered_findings.sort(
        key=lambda f: (_SEVERITY_RANK[f.severity], f.confidence_score),
        reverse=True,
    )
    capped_findings = filtered_findings[:max_comments]

    filtered_drifts = [
        d for d in output.doc_drifts if d.confidence_score >= confidence_threshold
    ]

    return PRReviewOutput(
        summary=output.summary.strip(),
        risk_level=output.risk_level,
        findings=capped_findings,
        doc_drifts=filtered_drifts,
    )
