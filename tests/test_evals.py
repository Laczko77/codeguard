"""Unit and integration tests for Epic 2.3: Golden Dataset & DeepEval CI Pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import yaml
from deepeval.test_case import LLMTestCase

from codeguard.agents.schemas import PRReviewOutput, ReviewFinding
from codeguard.cli import main
from codeguard.config import Settings
from codeguard.evals.golden_dataset import (
    GoldenPRCase,
    build_default_golden_dataset,
    export_golden_dataset,
    load_golden_dataset,
)
from codeguard.evals.metrics import (
    BugRecallMetric,
    FixQualityJudgeMetric,
    FreeTierDeepEvalModel,
    SchemaComplianceMetric,
)
from codeguard.evals.runner import format_eval_report_markdown, run_eval_suite
from codeguard.llm.router import FreeTierLLMRouter


def test_golden_dataset_coverage_and_export(tmp_path: Path) -> None:
    cases = build_default_golden_dataset()
    assert len(cases) >= 30

    categories = {c.category for c in cases}
    expected_cats = {
        "security",
        "performance",
        "concurrency",
        "logic",
        "memory_leak",
        "doc_drift",
        "clean",
    }
    assert expected_cats <= categories

    languages = {c.language for c in cases}
    assert {"python", "typescript", "java", "kotlin", "csharp", "docs"} <= languages

    clean_cases = [c for c in cases if c.is_clean]
    assert len(clean_cases) >= 10

    out_path = export_golden_dataset(tmp_path / "golden.json")
    reloaded = load_golden_dataset(out_path)
    assert len(reloaded) == len(cases)


def test_deepeval_metrics_and_free_tier_judge() -> None:
    cases = build_default_golden_dataset()
    sqli_case = cases[0]

    good_output = PRReviewOutput(
        summary="SQL injection detected.",
        risk_level="CRITICAL",
        findings=[
            ReviewFinding(
                file_path=sqli_case.expected_file,
                line_number=11,
                severity="CRITICAL",
                category="security",
                issue_description="SQL injection via string formatting.",
                evidence_quote="cur.execute(f\"SELECT * FROM users WHERE email = '{email}'\")",
                suggested_fix=sqli_case.reference_fix,
                confidence_score=0.95,
            )
        ],
    )
    tc_good = LLMTestCase(
        input=sqli_case.diff,
        actual_output=good_output.model_dump_json(),
        expected_output=sqli_case.reference_fix,
    )

    recall = BugRecallMetric(sqli_case)
    assert recall.measure(tc_good) == 1.0
    assert recall.is_successful() is True

    schema_ok = SchemaComplianceMetric(sqli_case)
    assert schema_ok.measure(tc_good) == 1.0

    # Hallucinated line number fails SchemaComplianceMetric
    bad_line_output = PRReviewOutput(
        summary="Hallucinated line.",
        risk_level="HIGH",
        findings=[
            ReviewFinding(
                file_path=sqli_case.expected_file,
                line_number=999,
                severity="HIGH",
                category="security",
                issue_description="SQL injection.",
                evidence_quote="nonexistent_quote()",
                confidence_score=0.90,
            )
        ],
    )
    tc_bad = LLMTestCase(input=sqli_case.diff, actual_output=bad_line_output.model_dump_json())
    assert SchemaComplianceMetric(sqli_case).measure(tc_bad) == 0.0

    def judge_mock(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "text": json.dumps(
                                        {
                                            "score": 5,
                                            "reasoning": "Exact parameterized fix.",
                                        }
                                    )
                                }
                            ]
                        }
                    }
                ]
            },
        )

    settings = Settings(_env_file=None, gemini_api_key="gem-judge")
    judge_router = FreeTierLLMRouter.from_settings(
        settings, transport=httpx.MockTransport(judge_mock)
    )

    deepeval_llm = FreeTierDeepEvalModel(judge_router)
    assert "gemini" in deepeval_llm.get_model_name()

    judge_metric = FixQualityJudgeMetric(sqli_case, llm_router=judge_router)
    norm_score = judge_metric.measure(tc_good)
    assert judge_metric.raw_score_1_to_5 == 5.0
    assert norm_score == 1.0
    assert judge_metric.is_successful() is True


def test_eval_suite_thresholds_and_false_positive_gate() -> None:
    report = run_eval_suite()
    assert report.total_cases == 36
    assert report.bug_recall >= 0.80
    assert report.false_positive_rate < 0.15
    assert report.schema_compliance_rate == 1.0
    assert report.passed_thresholds is True

    # Predictor that flags clean PRs should fail FPR gate (< 15%)
    def noisy_predictor(case: GoldenPRCase) -> PRReviewOutput:
        return PRReviewOutput(
            summary="Flagged everything",
            risk_level="HIGH",
            findings=[
                ReviewFinding(
                    file_path=case.expected_file,
                    line_number=11,
                    severity="HIGH",
                    category="logic",
                    issue_description="Noisy false positive alert on clean code.",
                    evidence_quote="context",
                    confidence_score=0.85,
                )
            ],
        )

    noisy_report = run_eval_suite(predictor=noisy_predictor)
    assert noisy_report.false_positive_rate == 1.0
    assert noisy_report.passed_thresholds is False
    assert "FAILED" in format_eval_report_markdown(noisy_report)


def test_cli_eval_and_eval_workflow(capsys: object) -> None:
    assert main(["eval", "--offline-smoke"]) == 0
    out = capsys.readouterr().out  # type: ignore[attr-defined]
    assert "CodeGuard AI DeepEval Report" in out
    assert "PASSED" in out

    wf_path = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "evals.yml"
    wf = yaml.safe_load(wf_path.read_text(encoding="utf-8"))
    on_cfg = wf.get("on") or wf[True]
    paths = on_cfg["pull_request"]["paths"]
    assert "src/codeguard/prompts/**" in paths
    assert "src/codeguard/rag/**" in paths
