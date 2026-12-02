"""Automated DeepEval evaluation suite and 36-case Golden Dataset."""

from codeguard.evals.golden_dataset import (
    GoldenCategory,
    GoldenPRCase,
    build_default_golden_dataset,
    export_golden_dataset,
    load_golden_dataset,
)
from codeguard.evals.kpi_audit import (
    KPIAuditReport,
    format_kpi_audit_markdown,
    run_kpi_audit,
)
from codeguard.evals.metrics import (
    BugRecallMetric,
    FixQualityJudgeMetric,
    FreeTierDeepEvalModel,
    SchemaComplianceMetric,
    evaluate_bug_recall,
    evaluate_false_positive,
    evaluate_schema_compliance,
    judge_fix_quality_score,
)
from codeguard.evals.runner import (
    EvalCaseResult,
    EvalSuiteReport,
    build_agent_predictor,
    format_eval_report_markdown,
    run_eval_suite,
)

__all__ = [
    "BugRecallMetric",
    "EvalCaseResult",
    "EvalSuiteReport",
    "FixQualityJudgeMetric",
    "FreeTierDeepEvalModel",
    "GoldenCategory",
    "GoldenPRCase",
    "KPIAuditReport",
    "SchemaComplianceMetric",
    "build_agent_predictor",
    "build_default_golden_dataset",
    "evaluate_bug_recall",
    "evaluate_false_positive",
    "evaluate_schema_compliance",
    "export_golden_dataset",
    "format_eval_report_markdown",
    "format_kpi_audit_markdown",
    "judge_fix_quality_score",
    "load_golden_dataset",
    "run_eval_suite",
    "run_kpi_audit",
]
