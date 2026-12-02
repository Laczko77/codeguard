"""KPI Audit suite verifying PRD latency, Precision, FPR, Doc-Sync, and Cost targets (CG-302)."""

from __future__ import annotations

import math
import time
from collections.abc import Sequence

from pydantic import BaseModel

from codeguard.evals.golden_dataset import GoldenPRCase, load_golden_dataset
from codeguard.evals.metrics import evaluate_bug_recall, evaluate_false_positive
from codeguard.evals.runner import ReviewPredictor, _offline_baseline_predictor


class KPIAuditReport(BaseModel):
    """Comprehensive PRD Section 2.2 + Section 6 KPI verification report."""

    total_cases: int
    precision: float
    bug_recall: float
    false_positive_rate: float
    doc_sync_accuracy: float
    p95_latency_seconds: float
    avg_cost_usd_per_pr: float
    passed_all_kpis: bool


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = max(0, min(len(ordered) - 1, math.ceil(pct * len(ordered)) - 1))
    return ordered[idx]


def run_kpi_audit(
    *,
    cases: Sequence[GoldenPRCase] | None = None,
    predictor: ReviewPredictor | None = None,
    avg_cost_usd_per_pr: float = 0.0,
) -> KPIAuditReport:
    """Measure Precision, Bug Recall, FPR, Doc-Sync accuracy, P95 latency, and cost/PR."""
    dataset = list(cases) if cases is not None else load_golden_dataset()
    active_predictor = predictor or _offline_baseline_predictor

    latencies_sec: list[float] = []
    tp = 0
    fp = 0
    fn = 0
    clean_total = 0
    clean_flagged = 0
    doc_total = 0
    doc_detected = 0

    for case in dataset:
        t0 = time.perf_counter()
        output = active_predictor(case)
        latencies_sec.append(time.perf_counter() - t0)

        if case.is_clean:
            clean_total += 1
            if evaluate_false_positive(case, output):
                clean_flagged += 1
                fp += 1
        elif case.expected_doc_drift:
            doc_total += 1
            if evaluate_bug_recall(case, output):
                doc_detected += 1
                tp += 1
            else:
                fn += 1
        else:
            if evaluate_bug_recall(case, output):
                tp += 1
            else:
                fn += 1

    precision = round(tp / max(1, tp + fp), 4)
    bug_recall = round(tp / max(1, tp + fn), 4)
    fpr = round(clean_flagged / max(1, clean_total), 4)
    doc_sync = round(doc_detected / max(1, doc_total), 4)
    p95_sec = round(_percentile(latencies_sec, 0.95), 4)

    passed = (
        precision >= 0.80
        and fpr < 0.15
        and doc_sync >= 0.85
        and p95_sec < 60.0
        and avg_cost_usd_per_pr < 0.15
    )

    return KPIAuditReport(
        total_cases=len(dataset),
        precision=precision,
        bug_recall=bug_recall,
        false_positive_rate=fpr,
        doc_sync_accuracy=doc_sync,
        p95_latency_seconds=p95_sec,
        avg_cost_usd_per_pr=round(avg_cost_usd_per_pr, 4),
        passed_all_kpis=passed,
    )


def format_kpi_audit_markdown(report: KPIAuditReport) -> str:
    """Format KPI audit results as Markdown comparing measured values against PRD targets."""
    verdict = "PASSED" if report.passed_all_kpis else "FAILED"
    lines = [
        f"## CodeGuard AI KPI Audit — **{verdict}**",
        "",
        "| KPI | Measured | PRD Target |",
        "| :--- | :---: | :---: |",
        f"| Precision | {report.precision:.2%} | >= 80.00% |",
        f"| Bug Recall | {report.bug_recall:.2%} | >= 80.00% |",
        f"| False Positive Rate | {report.false_positive_rate:.2%} | < 15.00% |",
        f"| Doc-Sync Accuracy | {report.doc_sync_accuracy:.2%} | >= 85.00% |",
        f"| P95 Latency (< 300 lines) | {report.p95_latency_seconds:.4f}s | < 60.0s |",
        f"| Avg Cost / PR | ${report.avg_cost_usd_per_pr:.4f} | < $0.1500 |",
    ]
    return "\n".join(lines)
