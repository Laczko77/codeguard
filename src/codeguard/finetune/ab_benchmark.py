"""A/B comparison benchmark: Large API Model vs. Fine-tuned 7B–8B Model (CG-305)."""

from __future__ import annotations

import math
import time
from collections.abc import Sequence

from pydantic import BaseModel

from codeguard.evals.golden_dataset import GoldenPRCase, load_golden_dataset
from codeguard.evals.metrics import (
    evaluate_bug_recall,
    evaluate_false_positive,
    evaluate_schema_compliance,
    judge_fix_quality_score,
)
from codeguard.evals.runner import ReviewPredictor, _offline_baseline_predictor


class ABVariantMetrics(BaseModel):
    """Measured accuracy, latency, and cost metrics for one A/B model variant."""

    label: str
    precision: float
    bug_recall: float
    false_positive_rate: float
    schema_compliance_rate: float
    avg_judge_score: float
    p95_latency_ms: float
    avg_cost_usd_per_pr: float


class ABBenchmarkReport(BaseModel):
    """Comparison summary between Variant A (Large API) and Variant B (Fine-tuned 7B-8B)."""

    total_cases: int
    variant_a: ABVariantMetrics
    variant_b: ABVariantMetrics
    cost_reduction_pct: float
    latency_reduction_pct: float
    recall_delta: float
    fpr_delta: float
    passed_parity_gate: bool


def _p95_ms(latencies_ms: list[float]) -> float:
    if not latencies_ms:
        return 0.0
    ordered = sorted(latencies_ms)
    idx = max(0, min(len(ordered) - 1, math.ceil(0.95 * len(ordered)) - 1))
    return round(ordered[idx], 2)


def _evaluate_variant(
    *,
    label: str,
    dataset: Sequence[GoldenPRCase],
    predictor: ReviewPredictor,
    avg_cost_usd_per_pr: float,
) -> ABVariantMetrics:
    latencies_ms: list[float] = []
    tp = 0
    fp = 0
    fn = 0
    clean_total = 0
    clean_flagged = 0
    schema_ok = 0
    judge_sum = 0.0

    for case in dataset:
        t0 = time.perf_counter()
        output = predictor(case)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        if evaluate_schema_compliance(case, output):
            schema_ok += 1

        score_1_5, _ = judge_fix_quality_score(case, output)
        judge_sum += score_1_5

        if case.is_clean:
            clean_total += 1
            if evaluate_false_positive(case, output):
                clean_flagged += 1
                fp += 1
        else:
            if evaluate_bug_recall(case, output):
                tp += 1
            else:
                fn += 1

    total = max(1, len(dataset))
    return ABVariantMetrics(
        label=label,
        precision=round(tp / max(1, tp + fp), 4),
        bug_recall=round(tp / max(1, tp + fn), 4),
        false_positive_rate=round(clean_flagged / max(1, clean_total), 4),
        schema_compliance_rate=round(schema_ok / total, 4),
        avg_judge_score=round(judge_sum / total, 2),
        p95_latency_ms=_p95_ms(latencies_ms),
        avg_cost_usd_per_pr=round(avg_cost_usd_per_pr, 4),
    )


def run_ab_benchmark(
    *,
    cases: Sequence[GoldenPRCase] | None = None,
    predictor_a: ReviewPredictor | None = None,
    predictor_b: ReviewPredictor | None = None,
    label_a: str = "Large API Model (Baseline)",
    label_b: str = "Fine-tuned Qwen2.5-Coder-7B (QLoRA)",
    cost_a_usd: float = 0.12,
    cost_b_usd: float = 0.015,
) -> ABBenchmarkReport:
    """Run Variant A vs. Variant B across the Golden Dataset and compare KPIs."""
    dataset = list(cases) if cases is not None else load_golden_dataset()
    var_a = _evaluate_variant(
        label=label_a,
        dataset=dataset,
        predictor=predictor_a or _offline_baseline_predictor,
        avg_cost_usd_per_pr=cost_a_usd,
    )
    var_b = _evaluate_variant(
        label=label_b,
        dataset=dataset,
        predictor=predictor_b or _offline_baseline_predictor,
        avg_cost_usd_per_pr=cost_b_usd,
    )

    cost_red = (
        round(
            (
                (var_a.avg_cost_usd_per_pr - var_b.avg_cost_usd_per_pr)
                / var_a.avg_cost_usd_per_pr
            )
            * 100.0,
            2,
        )
        if var_a.avg_cost_usd_per_pr > 0
        else 0.0
    )
    lat_red = (
        round(((var_a.p95_latency_ms - var_b.p95_latency_ms) / var_a.p95_latency_ms) * 100.0, 2)
        if var_a.p95_latency_ms > 0
        else 0.0
    )
    recall_delta = round(var_b.bug_recall - var_a.bug_recall, 4)
    fpr_delta = round(var_b.false_positive_rate - var_a.false_positive_rate, 4)
    parity_ok = (
        var_b.bug_recall >= max(0.80, var_a.bug_recall - 0.05)
        and var_b.false_positive_rate < 0.15
        and var_b.schema_compliance_rate >= 0.95
    )

    return ABBenchmarkReport(
        total_cases=len(dataset),
        variant_a=var_a,
        variant_b=var_b,
        cost_reduction_pct=cost_red,
        latency_reduction_pct=lat_red,
        recall_delta=recall_delta,
        fpr_delta=fpr_delta,
        passed_parity_gate=parity_ok,
    )


def format_ab_report_markdown(report: ABBenchmarkReport) -> str:
    """Render an A/B comparison Markdown table for documentation and README."""
    a = report.variant_a
    b = report.variant_b
    lines = [
        f"### A/B Fine-Tuning Benchmark ({report.total_cases} Golden PRs)",
        "",
        "| Metric | Variant A (`" + a.label + "`) | Variant B (`" + b.label + "`) |",
        "| :--- | :---: | :---: |",
        f"| Precision | {a.precision:.2%} | {b.precision:.2%} |",
        f"| Bug Recall | {a.bug_recall:.2%} | {b.bug_recall:.2%} |",
        f"| False Positive Rate | {a.false_positive_rate:.2%} | {b.false_positive_rate:.2%} |",
        f"| Schema Compliance | {a.schema_compliance_rate:.2%} | {b.schema_compliance_rate:.2%} |",
        f"| LLM Judge (1–5) | {a.avg_judge_score:.2f} | {b.avg_judge_score:.2f} |",
        f"| P95 Latency (ms) | {a.p95_latency_ms:.2f} | {b.p95_latency_ms:.2f} |",
        f"| Est. Cost / PR | ${a.avg_cost_usd_per_pr:.4f} | ${b.avg_cost_usd_per_pr:.4f} |",
        "",
        f"**Cost Reduction:** `{report.cost_reduction_pct:.1f}%` | "
        f"**Parity Gate:** `{'PASSED' if report.passed_parity_gate else 'FAILED'}`",
    ]
    return "\n".join(lines)
