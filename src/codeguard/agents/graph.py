"""LangGraph 4-agent state machine for Enterprise PR Review & Doc-Sync (CG-201)."""

from __future__ import annotations

import json
import logging
import re
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from codeguard.agents.mvp_reviewer import MVPReviewResult, extract_json_object
from codeguard.agents.schemas import (
    DocDriftItem,
    PRReviewOutput,
    ReviewFinding,
    RiskLevel,
    validate_and_filter_review_output,
)
from codeguard.agents.tools import AgentToolset, ToolBudgetExceededError, ToolContext
from codeguard.config import Settings
from codeguard.github.client import PRMetadata
from codeguard.github.filter import ReviewMode
from codeguard.llm.router import ChatMessage, FreeTierLLMRouter, TaskRole
from codeguard.prompts.compressor import compress_sanitized_files, compress_text_context
from codeguard.prompts.loader import load_prompt, render_prompt
from codeguard.safety.injection import wrap_untrusted_text
from codeguard.safety.sanitizer import SanitizedPRPayload

logger = logging.getLogger(__name__)

_SEVERITY_PRIORITY: dict[str, int] = {
    "CRITICAL": 4,
    "HIGH": 3,
    "MEDIUM": 2,
    "NIT": 1,
}


class ReviewGraphState(TypedDict):
    """Deterministic state shared across the 4 LangGraph review nodes."""

    metadata: PRMetadata
    sanitized_payload: SanitizedPRPayload
    review_mode: ReviewMode

    triage_notes: str
    static_analysis_output: str
    code_context_xml: str
    doc_context_xml: str

    draft_summary: str
    draft_risk_level: RiskLevel
    candidate_findings: list[dict[str, Any]]
    candidate_doc_drifts: list[dict[str, Any]]
    final_output: PRReviewOutput | None

    iterations: int
    max_iterations: int
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    latency_ms: float
    used_provider: str
    used_model: str
    tool_calls_executed: list[str]
    agent_trace: list[str]


def _normalize_path(path: str) -> str:
    return path.replace("\\", "/").lstrip("./")


def _static_analysis_mentions_location(
    static_output: str,
    file_path: str,
    line_number: int,
) -> bool:
    if not static_output or static_output.startswith(("No static analysis", "Ruff reported 0")):
        return False
    norm_path = re.escape(_normalize_path(file_path))
    pattern = re.compile(rf"{norm_path}:{line_number}\b")
    return bool(pattern.search(static_output.replace("\\", "/")))


def deterministic_critic_filter(
    *,
    raw_findings: list[dict[str, Any]],
    raw_doc_drifts: list[dict[str, Any]],
    sanitized_payload: SanitizedPRPayload,
    code_context: str,
    static_analysis_output: str,
    confidence_threshold: float,
    enable_nit: bool,
) -> tuple[list[ReviewFinding], list[DocDriftItem]]:
    """Filter hallucinations, low-confidence items, linter overlaps, and duplicates."""
    combined_corpus = "\n".join(
        [f.sanitized_patch for f in sanitized_payload.files] + [code_context]
    )

    deduped: dict[tuple[str, int], ReviewFinding] = {}
    for item in raw_findings:
        try:
            finding = ReviewFinding.model_validate(item)
        except Exception:
            continue

        if finding.confidence_score < confidence_threshold:
            continue
        if finding.severity == "NIT" and not enable_nit:
            continue

        quote = finding.evidence_quote.strip()
        if not quote or quote not in combined_corpus:
            continue

        if _static_analysis_mentions_location(
            static_analysis_output, finding.file_path, finding.line_number
        ):
            continue

        key = (_normalize_path(finding.file_path), finding.line_number)
        existing = deduped.get(key)
        if existing is None:
            deduped[key] = finding
        else:
            existing_rank = (_SEVERITY_PRIORITY[existing.severity], existing.confidence_score)
            new_rank = (_SEVERITY_PRIORITY[finding.severity], finding.confidence_score)
            if new_rank > existing_rank:
                deduped[key] = finding

    kept_drifts: list[DocDriftItem] = []
    seen_drift_keys: set[tuple[str, str]] = set()
    for item in raw_doc_drifts:
        try:
            drift = DocDriftItem.model_validate(item)
        except Exception:
            continue
        if drift.confidence_score < confidence_threshold:
            continue
        dkey = (_normalize_path(drift.doc_path), _normalize_path(drift.related_code_path))
        if dkey in seen_drift_keys:
            continue
        seen_drift_keys.add(dkey)
        kept_drifts.append(drift)

    return list(deduped.values()), kept_drifts


def _chat_json(
    router: FreeTierLLMRouter,
    sys_prompt: str,
    user_prompt: str,
    *,
    task_role: TaskRole = "default",
) -> Any:
    return router.chat(
        [
            ChatMessage(role="system", content=sys_prompt),
            ChatMessage(role="user", content=user_prompt),
        ],
        json_mode=True,
        task_role=task_role,
    )


class MultiAgentReviewOrchestrator:
    """LangGraph orchestrator coordinating Triage, Code/Security, Doc-Sync, and Critic."""

    def __init__(
        self,
        *,
        settings: Settings,
        llm_router: FreeTierLLMRouter,
        tool_context: ToolContext | None = None,
    ) -> None:
        self._settings = settings
        self._router = llm_router
        self._tool_context = tool_context or ToolContext()

    def _build_graph(self, toolset: AgentToolset) -> Any:
        settings = self._settings
        router = self._router

        def triage_node(state: ReviewGraphState) -> dict[str, Any]:
            if state["iterations"] >= state["max_iterations"]:
                return {"agent_trace": [*state["agent_trace"], "triage:skipped_budget"]}

            tpl = load_prompt("triage", version="v1")
            meta = state["metadata"]
            sanitized = state["sanitized_payload"]
            compressed_files, _ = compress_sanitized_files(
                sanitized.files, max_total_chars=settings.prompt_max_context_chars
            )
            sys_p, user_p = render_prompt(
                tpl,
                repo=meta.repo,
                pr_number=meta.pr_number,
                review_mode=state["review_mode"],
                wrapped_title_xml=sanitized.wrapped_title_xml,
                wrapped_body_xml=sanitized.wrapped_body_xml,
                files=compressed_files,
            )
            resp = _chat_json(router, sys_p, user_p, task_role="triage")

            triage_notes = ""
            code_queries: list[str] = []
            doc_queries: list[str] = []
            files_to_inspect: list[str] = []
            try:
                parsed = extract_json_object(resp.content)
                triage_notes = str(parsed.get("triage_notes") or "")
                code_queries = [str(q) for q in (parsed.get("code_queries") or [])[:3]]
                doc_queries = [str(q) for q in (parsed.get("doc_queries") or [])[:3]]
                files_to_inspect = [str(p) for p in (parsed.get("files_to_inspect") or [])[:2]]
            except ValueError:
                triage_notes = "Default triage fallback."

            if not doc_queries and sanitized.files:
                doc_queries = [f.path for f in sanitized.files[:2]]

            static_out = "No static analysis output available."
            code_parts: list[str] = []
            doc_parts: list[str] = []

            try:
                static_out = toolset.execute("get_static_analysis_output", {})
                for query in code_queries:
                    code_parts.append(
                        toolset.execute("search_codebase", {"query": query, "limit": 3})
                    )
                for path in files_to_inspect:
                    code_parts.append(toolset.execute("get_file_content", {"path": path}))
                for query in doc_queries:
                    doc_parts.append(toolset.execute("search_docs", {"query": query, "limit": 3}))
            except ToolBudgetExceededError:
                pass

            wrapped_static = wrap_untrusted_text(
                "untrusted_context",
                compress_text_context(static_out, max_chars=4000),
                neutralize=True,
            ).wrapped_xml
            wrapped_code = wrap_untrusted_text(
                "untrusted_context",
                compress_text_context("\n\n".join(code_parts) or "None", max_chars=8000),
                neutralize=True,
            ).wrapped_xml
            wrapped_docs = wrap_untrusted_text(
                "untrusted_context",
                compress_text_context("\n\n".join(doc_parts) or "None", max_chars=8000),
                neutralize=True,
            ).wrapped_xml

            return {
                "triage_notes": triage_notes,
                "static_analysis_output": static_out,
                "code_context_xml": wrapped_code,
                "doc_context_xml": wrapped_docs,
                "iterations": state["iterations"] + 1,
                "prompt_tokens": state["prompt_tokens"] + resp.prompt_tokens,
                "completion_tokens": state["completion_tokens"] + resp.completion_tokens,
                "total_tokens": state["total_tokens"] + resp.total_tokens,
                "latency_ms": state["latency_ms"] + resp.latency_ms,
                "used_provider": resp.provider,
                "used_model": resp.model,
                "tool_calls_executed": list(toolset.executed_tools),
                "agent_trace": [*state["agent_trace"], "triage_context"],
                "_static_xml": wrapped_static,  # harmless extra ignored by TypedDict at runtime
            }

        def code_reviewer_node(state: ReviewGraphState) -> dict[str, Any]:
            if state["iterations"] >= state["max_iterations"]:
                return {"agent_trace": [*state["agent_trace"], "code_reviewer:skipped_budget"]}

            tpl = load_prompt("code_reviewer", version="v1")
            static_xml = wrap_untrusted_text(
                "untrusted_context", state["static_analysis_output"], neutralize=True
            ).wrapped_xml
            compressed_files, _ = compress_sanitized_files(
                state["sanitized_payload"].files,
                max_total_chars=settings.prompt_max_context_chars,
            )
            sys_p, user_p = render_prompt(
                tpl,
                review_mode=state["review_mode"],
                triage_notes=state["triage_notes"],
                static_analysis_xml=static_xml,
                code_context_xml=state["code_context_xml"],
                files=compressed_files,
            )
            resp = _chat_json(router, sys_p, user_p, task_role="reviewer")

            draft_summary = "Code review completed."
            draft_risk: RiskLevel = "LOW"
            findings: list[dict[str, Any]] = []
            try:
                parsed = extract_json_object(resp.content)
                draft_summary = str(parsed.get("summary") or draft_summary)
                raw_risk = str(parsed.get("risk_level") or "LOW").upper()
                if raw_risk in ("LOW", "MEDIUM", "HIGH", "CRITICAL"):
                    draft_risk = raw_risk  # type: ignore[assignment]
                if isinstance(parsed.get("findings"), list):
                    findings = [x for x in parsed["findings"] if isinstance(x, dict)]
            except ValueError:
                logger.warning("Code reviewer returned non-JSON output; continuing.")

            return {
                "draft_summary": draft_summary,
                "draft_risk_level": draft_risk,
                "candidate_findings": findings,
                "iterations": state["iterations"] + 1,
                "prompt_tokens": state["prompt_tokens"] + resp.prompt_tokens,
                "completion_tokens": state["completion_tokens"] + resp.completion_tokens,
                "total_tokens": state["total_tokens"] + resp.total_tokens,
                "latency_ms": state["latency_ms"] + resp.latency_ms,
                "used_provider": resp.provider,
                "used_model": resp.model,
                "agent_trace": [*state["agent_trace"], "code_security_reviewer"],
            }

        def doc_sync_node(state: ReviewGraphState) -> dict[str, Any]:
            if state["iterations"] >= state["max_iterations"]:
                return {"agent_trace": [*state["agent_trace"], "doc_sync:skipped_budget"]}

            tpl = load_prompt("doc_sync", version="v1")
            compressed_files, _ = compress_sanitized_files(
                state["sanitized_payload"].files,
                max_total_chars=settings.prompt_max_context_chars,
            )
            sys_p, user_p = render_prompt(
                tpl,
                triage_notes=state["triage_notes"],
                doc_context_xml=state["doc_context_xml"],
                files=compressed_files,
            )
            resp = _chat_json(router, sys_p, user_p, task_role="doc_sync")

            doc_drifts: list[dict[str, Any]] = []
            try:
                parsed = extract_json_object(resp.content)
                if isinstance(parsed.get("doc_drifts"), list):
                    doc_drifts = [x for x in parsed["doc_drifts"] if isinstance(x, dict)]
            except ValueError:
                logger.warning("Doc-Sync agent returned non-JSON output; continuing.")

            return {
                "candidate_doc_drifts": doc_drifts,
                "iterations": state["iterations"] + 1,
                "prompt_tokens": state["prompt_tokens"] + resp.prompt_tokens,
                "completion_tokens": state["completion_tokens"] + resp.completion_tokens,
                "total_tokens": state["total_tokens"] + resp.total_tokens,
                "latency_ms": state["latency_ms"] + resp.latency_ms,
                "used_provider": resp.provider,
                "used_model": resp.model,
                "agent_trace": [*state["agent_trace"], "doc_sync_agent"],
            }

        def critic_node(state: ReviewGraphState) -> dict[str, Any]:
            pre_findings, pre_drifts = deterministic_critic_filter(
                raw_findings=state["candidate_findings"],
                raw_doc_drifts=state["candidate_doc_drifts"],
                sanitized_payload=state["sanitized_payload"],
                code_context=state["code_context_xml"],
                static_analysis_output=state["static_analysis_output"],
                confidence_threshold=settings.confidence_threshold,
                enable_nit=settings.enable_nit_comments,
            )

            fallback_output = validate_and_filter_review_output(
                PRReviewOutput(
                    summary=state["draft_summary"] or "PR review completed.",
                    risk_level=state["draft_risk_level"],
                    findings=pre_findings,
                    doc_drifts=pre_drifts,
                ),
                confidence_threshold=settings.confidence_threshold,
                enable_nit=settings.enable_nit_comments,
                max_comments=settings.max_comments_per_pr,
            )

            # Skip extra LLM Critic call if nothing survived deterministic filtering or budget hit.
            if (not pre_findings and not pre_drifts) or (
                state["iterations"] >= state["max_iterations"]
            ):
                return {
                    "final_output": fallback_output,
                    "agent_trace": [*state["agent_trace"], "critic_deduplicator:deterministic"],
                }

            tpl = load_prompt("critic", version="v1")
            static_xml = wrap_untrusted_text(
                "untrusted_context", state["static_analysis_output"], neutralize=True
            ).wrapped_xml
            sys_p, user_p = render_prompt(
                tpl,
                max_comments=settings.max_comments_per_pr,
                enable_nit=settings.enable_nit_comments,
                static_analysis_xml=static_xml,
                candidate_findings=pre_findings,
                candidate_findings_json=json.dumps(
                    [f.model_dump() for f in pre_findings], indent=2
                ),
                candidate_doc_drifts=pre_drifts,
                candidate_doc_drifts_json=json.dumps(
                    [d.model_dump() for d in pre_drifts], indent=2
                ),
                draft_summary=state["draft_summary"],
                draft_risk_level=state["draft_risk_level"],
            )
            resp = _chat_json(router, sys_p, user_p, task_role="critic")

            final_output = fallback_output
            try:
                parsed = extract_json_object(resp.content)
                critic_model = PRReviewOutput.model_validate(parsed)
                final_output = validate_and_filter_review_output(
                    critic_model,
                    confidence_threshold=settings.confidence_threshold,
                    enable_nit=settings.enable_nit_comments,
                    max_comments=settings.max_comments_per_pr,
                )
            except Exception as exc:
                logger.warning("Critic LLM output invalid (%s); using deterministic output.", exc)

            return {
                "final_output": final_output,
                "iterations": state["iterations"] + 1,
                "prompt_tokens": state["prompt_tokens"] + resp.prompt_tokens,
                "completion_tokens": state["completion_tokens"] + resp.completion_tokens,
                "total_tokens": state["total_tokens"] + resp.total_tokens,
                "latency_ms": state["latency_ms"] + resp.latency_ms,
                "used_provider": resp.provider,
                "used_model": resp.model,
                "agent_trace": [*state["agent_trace"], "critic_deduplicator"],
            }

        def route_after_triage(state: ReviewGraphState) -> str:
            if state["iterations"] >= state["max_iterations"]:
                return "critic_deduplicator"
            return "code_security_reviewer"

        def route_after_reviewer(state: ReviewGraphState) -> str:
            if state["iterations"] >= state["max_iterations"]:
                return "critic_deduplicator"
            return "doc_sync_agent"

        builder: StateGraph[ReviewGraphState] = StateGraph(ReviewGraphState)
        builder.add_node("triage_context", triage_node)
        builder.add_node("code_security_reviewer", code_reviewer_node)
        builder.add_node("doc_sync_agent", doc_sync_node)
        builder.add_node("critic_deduplicator", critic_node)

        builder.add_edge(START, "triage_context")
        builder.add_conditional_edges(
            "triage_context",
            route_after_triage,
            {
                "code_security_reviewer": "code_security_reviewer",
                "critic_deduplicator": "critic_deduplicator",
            },
        )
        builder.add_conditional_edges(
            "code_security_reviewer",
            route_after_reviewer,
            {
                "doc_sync_agent": "doc_sync_agent",
                "critic_deduplicator": "critic_deduplicator",
            },
        )
        builder.add_edge("doc_sync_agent", "critic_deduplicator")
        builder.add_edge("critic_deduplicator", END)
        return builder.compile()

    def review(
        self,
        *,
        metadata: PRMetadata,
        sanitized_payload: SanitizedPRPayload,
        review_mode: ReviewMode,
    ) -> MVPReviewResult:
        """Execute the 4-node LangGraph state machine bounded by `max_agent_iterations`."""
        toolset = AgentToolset(
            context=self._tool_context,
            max_iterations=self._settings.max_agent_iterations,
        )
        graph = self._build_graph(toolset)

        initial_state: ReviewGraphState = {
            "metadata": metadata,
            "sanitized_payload": sanitized_payload,
            "review_mode": review_mode,
            "triage_notes": "",
            "static_analysis_output": "",
            "code_context_xml": "",
            "doc_context_xml": "",
            "draft_summary": "PR review completed.",
            "draft_risk_level": "LOW",
            "candidate_findings": [],
            "candidate_doc_drifts": [],
            "final_output": None,
            "iterations": 0,
            "max_iterations": self._settings.max_agent_iterations,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "latency_ms": 0.0,
            "used_provider": "",
            "used_model": "",
            "tool_calls_executed": [],
            "agent_trace": [],
        }

        final_state: ReviewGraphState = graph.invoke(
            initial_state,
            config={"recursion_limit": self._settings.max_agent_iterations + 4},
        )
        final_output = final_state["final_output"] or PRReviewOutput(
            summary=final_state["draft_summary"],
            risk_level=final_state["draft_risk_level"],
        )

        return MVPReviewResult(
            review_output=final_output,
            provider=final_state["used_provider"],
            model=final_state["used_model"],
            prompt_version="langgraph-v1",
            iterations=final_state["iterations"],
            prompt_tokens=final_state["prompt_tokens"],
            completion_tokens=final_state["completion_tokens"],
            total_tokens=final_state["total_tokens"],
            latency_ms=round(final_state["latency_ms"], 2),
            tool_calls_executed=final_state["tool_calls_executed"],
            architecture="multi_agent",
            agent_trace=final_state["agent_trace"],
        )
