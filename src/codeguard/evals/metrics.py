"""DeepEval-compatible metrics and Free-Tier LLM-as-a-Judge (PRD 5.5, CG-206)."""

from __future__ import annotations

from typing import Any

from deepeval.metrics import BaseMetric
from deepeval.models import DeepEvalBaseLLM
from deepeval.test_case import LLMTestCase

from codeguard.agents.mvp_reviewer import extract_json_object
from codeguard.agents.schemas import PRReviewOutput
from codeguard.evals.golden_dataset import GoldenPRCase
from codeguard.github.diff import parse_unified_diff
from codeguard.github.filter import filter_pr_diff
from codeguard.github.publisher import validate_findings_against_diff
from codeguard.llm.router import ChatMessage, FreeTierLLMRouter
from codeguard.prompts.loader import load_prompt, render_prompt


class FreeTierDeepEvalModel(DeepEvalBaseLLM):  # type: ignore[no-untyped-call]
    """Adapter allowing DeepEval metrics to run on CodeGuard's FreeTierLLMRouter."""

    def __init__(self, router: FreeTierLLMRouter) -> None:
        self._router = router
        super().__init__(model=self.get_model_name())

    def load_model(self, *_args: Any, **_kwargs: Any) -> Any:
        """Return underlying FreeTierLLMRouter."""
        return self._router

    def generate(self, prompt: str, **_kwargs: Any) -> str:
        """Generate a response synchronously via FreeTierLLMRouter."""
        resp = self._router.chat([ChatMessage(role="user", content=prompt)], json_mode=True)
        return resp.content

    async def a_generate(self, prompt: str, **_kwargs: Any) -> str:
        """Async wrapper delegating to synchronous generate."""
        return self.generate(prompt)

    def get_model_name(self) -> str:
        """Return primary provider/model identifier."""
        if self._router.routes:
            r = self._router.routes[0]
            return f"{r.provider}/{r.model}"
        return "free-tier-router"


def _normalize_path(path: str) -> str:
    return path.replace("\\", "/").lstrip("./")


def evaluate_bug_recall(case: GoldenPRCase, output: PRReviewOutput) -> bool:
    """Return True if a defective PR case was accurately detected."""
    if case.is_clean:
        return True

    expected_path = _normalize_path(case.expected_file)
    if case.expected_doc_drift:
        if not output.doc_drifts:
            return False
        combined_drift = " ".join(
            f"{d.doc_path} {d.related_code_path} {d.drift_description} {d.suggested_update}"
            for d in output.doc_drifts
        ).lower()
        if case.expected_keywords:
            return any(kw.lower() in combined_drift for kw in case.expected_keywords)
        return True

    matching_findings = [
        f for f in output.findings if _normalize_path(f.file_path) == expected_path
    ]
    if not matching_findings:
        return False

    if not case.expected_keywords:
        return True

    haystack = " ".join(
        f"{f.category} {f.issue_description} {f.suggested_fix}" for f in matching_findings
    ).lower()
    return any(kw.lower() in haystack for kw in case.expected_keywords)


def evaluate_false_positive(case: GoldenPRCase, output: PRReviewOutput) -> bool:
    """Return True if a clean PR falsely triggered a CRITICAL/HIGH finding or doc drift."""
    if not case.is_clean:
        return False
    return any(f.severity in {"CRITICAL", "HIGH"} for f in output.findings) or bool(
        output.doc_drifts
    )


def evaluate_schema_compliance(case: GoldenPRCase, output: PRReviewOutput) -> bool:
    """Verify Pydantic validity and zero hallucinated file paths or diff line numbers."""
    filtered = filter_pr_diff(parse_unified_diff(case.diff))
    plan = validate_findings_against_diff(output, filtered)
    return plan.dropped_hallucinated_count == 0


def judge_fix_quality_score(
    case: GoldenPRCase,
    output: PRReviewOutput,
    *,
    llm_router: FreeTierLLMRouter | None = None,
) -> tuple[float, str]:
    """Score fix/doc-update quality on a 1–5 scale using LLM-as-a-Judge (or heuristic fallback)."""
    if case.is_clean:
        if not evaluate_false_positive(case, output):
            return 5.0, "Clean PR correctly received no false-positive alerts."
        return 1.0, "Clean PR received false-positive findings."

    suggested_parts: list[str] = []
    issue_parts: list[str] = []
    for f in output.findings:
        issue_parts.append(f.issue_description)
        if f.suggested_fix.strip():
            suggested_parts.append(f.suggested_fix)
    for d in output.doc_drifts:
        issue_parts.append(d.drift_description)
        if d.suggested_update.strip():
            suggested_parts.append(d.suggested_update)

    suggested_text = "\n".join(suggested_parts).strip()
    issue_text = "\n".join(issue_parts).strip()
    if not issue_text:
        return 1.0, "No relevant finding or doc drift was reported."

    if llm_router is not None and llm_router.has_routes():
        tpl = load_prompt("judge", version="v1")
        sys_p, user_p = render_prompt(
            tpl,
            category=case.category,
            issue_description=issue_text,
            reference_fix=case.reference_fix or "N/A",
            suggested_fix=suggested_text or "(none provided)",
        )
        try:
            resp = llm_router.chat(
                [
                    ChatMessage(role="system", content=sys_p),
                    ChatMessage(role="user", content=user_p),
                ],
                json_mode=True,
            )
            parsed = extract_json_object(resp.content)
            raw_score = float(parsed.get("score", 3))
            clamped = max(1.0, min(5.0, raw_score))
            reason = str(parsed.get("reasoning") or "LLM Judge evaluation.")
            return clamped, reason
        except Exception:
            pass

    # Deterministic offline heuristic fallback (1-5 scale)
    detected = evaluate_bug_recall(case, output)
    if not detected:
        return 1.5, "Expected defect or doc drift was missed."
    if suggested_text:
        return 4.5, "Defect detected with concrete fix/update suggestion."
    return 3.5, "Defect detected without concrete suggested code replacement."


class BugRecallMetric(BaseMetric):  # type: ignore[no-untyped-call]
    """DeepEval BaseMetric measuring whether defective PR cases are detected."""

    def __init__(self, case: GoldenPRCase, threshold: float = 1.0) -> None:
        self.case = case
        self._min_threshold = threshold
        self.threshold = threshold
        self.score: float = 0.0
        self.reason: str = ""
        self.success: bool = False

    def measure(self, test_case: LLMTestCase, *_args: Any, **_kwargs: Any) -> float:
        """Evaluate bug recall against serialized PRReviewOutput in `actual_output`."""
        output = PRReviewOutput.model_validate_json(test_case.actual_output or "{}")
        passed = evaluate_bug_recall(self.case, output)
        score = 1.0 if passed else 0.0
        self.score = score
        self.success = score >= self._min_threshold
        self.reason = "Defect detected." if passed else "Expected defect missed."
        return score

    async def a_measure(self, test_case: LLMTestCase, *args: Any, **kwargs: Any) -> float:
        """Async wrapper for DeepEval compatibility."""
        return self.measure(test_case, *args, **kwargs)

    def is_successful(self) -> bool:
        """Return metric pass status."""
        return self.success

    @property
    def __name__(self) -> str:
        return "BugRecall"


class SchemaComplianceMetric(BaseMetric):  # type: ignore[no-untyped-call]
    """DeepEval BaseMetric checking valid JSON schema and zero hallucinated diff lines."""

    def __init__(self, case: GoldenPRCase, threshold: float = 1.0) -> None:
        self.case = case
        self._min_threshold = threshold
        self.threshold = threshold
        self.score: float = 0.0
        self.reason: str = ""
        self.success: bool = False

    def measure(self, test_case: LLMTestCase, *_args: Any, **_kwargs: Any) -> float:
        """Validate Pydantic JSON schema and diff line numbers."""
        try:
            output = PRReviewOutput.model_validate_json(test_case.actual_output or "{}")
            compliant = evaluate_schema_compliance(self.case, output)
        except Exception as exc:
            compliant = False
            self.reason = f"Schema error: {exc}"
        else:
            self.reason = (
                "Valid schema and diff lines."
                if compliant
                else "Hallucinated file path or line number."
            )
        score = 1.0 if compliant else 0.0
        self.score = score
        self.success = score >= self._min_threshold
        return score

    async def a_measure(self, test_case: LLMTestCase, *args: Any, **kwargs: Any) -> float:
        """Async wrapper for DeepEval compatibility."""
        return self.measure(test_case, *args, **kwargs)

    def is_successful(self) -> bool:
        """Return metric pass status."""
        return self.success

    @property
    def __name__(self) -> str:
        return "SchemaCompliance"


class FixQualityJudgeMetric(BaseMetric):  # type: ignore[no-untyped-call]
    """DeepEval BaseMetric wrapping 1–5 LLM-as-a-Judge fix quality evaluation."""

    def __init__(
        self,
        case: GoldenPRCase,
        *,
        llm_router: FreeTierLLMRouter | None = None,
        threshold: float = 0.6,
    ) -> None:
        self.case = case
        self._router = llm_router
        self._min_threshold = threshold
        self.threshold = threshold
        self.score: float = 0.0
        self.raw_score_1_to_5: float = 1.0
        self.reason: str = ""
        self.success: bool = False

    def measure(self, test_case: LLMTestCase, *_args: Any, **_kwargs: Any) -> float:
        """Score suggested fix 1–5 and normalize to [0, 1] for DeepEval."""
        output = PRReviewOutput.model_validate_json(test_case.actual_output or "{}")
        raw_1_to_5, reason = judge_fix_quality_score(
            self.case, output, llm_router=self._router
        )
        self.raw_score_1_to_5 = raw_1_to_5
        score = round(raw_1_to_5 / 5.0, 4)
        self.score = score
        self.reason = reason
        self.success = score >= self._min_threshold
        return score

    async def a_measure(self, test_case: LLMTestCase, *args: Any, **kwargs: Any) -> float:
        """Async wrapper for DeepEval compatibility."""
        return self.measure(test_case, *args, **kwargs)

    def is_successful(self) -> bool:
        """Return metric pass status."""
        return self.success

    @property
    def __name__(self) -> str:
        return "FixQualityJudge"
