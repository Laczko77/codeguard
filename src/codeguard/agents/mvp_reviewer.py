"""MVP Single-Agent Code Review & Doc-Sync pipeline (CG-115)."""

from __future__ import annotations

import json
import re
from typing import Any

from pydantic import BaseModel, Field

from codeguard.agents.schemas import PRReviewOutput, validate_and_filter_review_output
from codeguard.agents.tools import AgentToolset, ToolBudgetExceededError, ToolContext
from codeguard.config import Settings
from codeguard.github.client import PRMetadata
from codeguard.github.filter import ReviewMode
from codeguard.llm.router import ChatMessage, FreeTierLLMRouter
from codeguard.prompts.loader import load_prompt, render_prompt
from codeguard.safety.injection import wrap_untrusted_text
from codeguard.safety.sanitizer import SanitizedPRPayload

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)


class MVPReviewResult(BaseModel):
    """Complete result and execution metrics from a single- or multi-agent review."""

    review_output: PRReviewOutput
    provider: str
    model: str
    prompt_version: str
    iterations: int
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    latency_ms: float = 0.0
    tool_calls_executed: list[str] = Field(default_factory=list)
    architecture: str = "single_agent"
    agent_trace: list[str] = Field(default_factory=list)


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """Parse a JSON object from LLM text, handling optional markdown code fences."""
    stripped = raw_text.strip()
    fence_match = _JSON_FENCE_RE.search(stripped)
    candidate = fence_match.group(1).strip() if fence_match else stripped

    try:
        parsed = json.loads(candidate)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    start = candidate.find("{")
    end = candidate.rfind("}")
    if start != -1 and end > start:
        parsed = json.loads(candidate[start : end + 1])
        if isinstance(parsed, dict):
            return parsed

    raise ValueError("LLM response did not contain a valid JSON object.")


class MVPReviewAgent:
    """Single-agent reviewer combining Code/Security analysis and Doc-Sync checks."""

    def __init__(
        self,
        *,
        settings: Settings,
        llm_router: FreeTierLLMRouter,
        tool_context: ToolContext | None = None,
        prompt_version: str = "v1",
    ) -> None:
        self._settings = settings
        self._router = llm_router
        self._tool_context = tool_context or ToolContext()
        self._prompt_version = prompt_version

    def review(
        self,
        *,
        metadata: PRMetadata,
        sanitized_payload: SanitizedPRPayload,
        review_mode: ReviewMode,
    ) -> MVPReviewResult:
        """Execute bounded tool-calling review loop and return validated structured output."""
        template = load_prompt("mvp_reviewer", version=self._prompt_version)
        sys_prompt, user_prompt = render_prompt(
            template,
            repo=metadata.repo,
            pr_number=metadata.pr_number,
            review_mode=review_mode,
            enable_nit=self._settings.enable_nit_comments,
            max_comments=self._settings.max_comments_per_pr,
            wrapped_title_xml=sanitized_payload.wrapped_title_xml,
            wrapped_body_xml=sanitized_payload.wrapped_body_xml,
            files=sanitized_payload.files,
        )

        messages: list[ChatMessage] = [
            ChatMessage(role="system", content=sys_prompt),
            ChatMessage(role="user", content=user_prompt),
        ]
        toolset = AgentToolset(
            context=self._tool_context,
            max_iterations=self._settings.max_agent_iterations,
        )
        tool_specs = toolset.tool_specs()

        total_prompt_tokens = 0
        total_completion_tokens = 0
        total_tokens = 0
        total_latency_ms = 0.0
        used_provider = ""
        used_model = ""
        final_content = ""
        iterations = 0

        for step in range(1, self._settings.max_agent_iterations + 1):
            iterations = step
            is_last_step = step == self._settings.max_agent_iterations
            response = self._router.chat(
                messages,
                tools=None if is_last_step else tool_specs,
                json_mode=True,
            )
            used_provider = response.provider
            used_model = response.model
            total_prompt_tokens += response.prompt_tokens
            total_completion_tokens += response.completion_tokens
            total_tokens += response.total_tokens
            total_latency_ms += response.latency_ms

            if response.tool_calls and not is_last_step:
                messages.append(
                    ChatMessage(
                        role="assistant",
                        content=response.content,
                        tool_calls=response.tool_calls,
                    )
                )
                for call in response.tool_calls:
                    try:
                        raw_result = toolset.execute(call.name, call.arguments)
                    except ToolBudgetExceededError as exc:
                        raw_result = str(exc)
                    # Wrap repository/RAG tool outputs in untrusted XML tags too.
                    wrapped_tool = wrap_untrusted_text(
                        "untrusted_context", raw_result, neutralize=True
                    )
                    messages.append(
                        ChatMessage(
                            role="tool",
                            content=wrapped_tool.wrapped_xml,
                            tool_call_id=call.id,
                            name=call.name,
                        )
                    )
                continue

            final_content = response.content
            break

        raw_obj = extract_json_object(final_content)
        parsed_output = PRReviewOutput.model_validate(raw_obj)
        validated_output = validate_and_filter_review_output(
            parsed_output,
            confidence_threshold=self._settings.confidence_threshold,
            enable_nit=self._settings.enable_nit_comments,
            max_comments=self._settings.max_comments_per_pr,
        )

        return MVPReviewResult(
            review_output=validated_output,
            provider=used_provider,
            model=used_model,
            prompt_version=template.version,
            iterations=iterations,
            prompt_tokens=total_prompt_tokens,
            completion_tokens=total_completion_tokens,
            total_tokens=total_tokens,
            latency_ms=round(total_latency_ms, 2),
            tool_calls_executed=list(toolset.executed_tools),
        )
