"""Free-tier LLM client and automatic multi-provider fallback router (PRD 5.6)."""

from __future__ import annotations

import json
import logging
import time
import uuid
from typing import Any, Literal

import httpx
from pydantic import BaseModel, Field

from codeguard.config import LLMProvider, Settings

logger = logging.getLogger(__name__)

TaskRole = Literal["default", "triage", "reviewer", "doc_sync", "critic"]


class LLMRouterError(RuntimeError):
    """Raised when all configured LLM routes fail or rate-limit."""


class ToolSpec(BaseModel):
    """JSON-schema description of an agent tool."""

    name: str
    description: str
    parameters: dict[str, Any]


class ToolCall(BaseModel):
    """Normalized tool invocation emitted by an LLM."""

    id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class ChatMessage(BaseModel):
    """Provider-agnostic chat message."""

    role: Literal["system", "user", "assistant", "tool"]
    content: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tool_call_id: str | None = None
    name: str | None = None


class LLMResponse(BaseModel):
    """Normalized LLM completion response."""

    content: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    provider: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    latency_ms: float = 0.0


class LLMRoute(BaseModel):
    """Single provider/model endpoint in the fallback chain."""

    provider: LLMProvider
    model: str
    api_key: str | None = None
    base_url: str | None = None


def _strip_provider_prefix(model: str, provider: str) -> str:
    prefix = f"{provider}/"
    if model.startswith(prefix):
        return model[len(prefix) :]
    return model


def _build_single_route(
    settings: Settings, provider: LLMProvider, model: str
) -> LLMRoute | None:
    if provider == "gemini":
        if settings.gemini_api_key is None:
            return None
        return LLMRoute(
            provider="gemini",
            model=_strip_provider_prefix(model, "gemini"),
            api_key=settings.gemini_api_key.get_secret_value(),
            base_url="https://generativelanguage.googleapis.com/v1beta",
        )
    if provider == "openrouter":
        if settings.openrouter_api_key is None:
            return None
        return LLMRoute(
            provider="openrouter",
            model=_strip_provider_prefix(model, "openrouter"),
            api_key=settings.openrouter_api_key.get_secret_value(),
            base_url="https://openrouter.ai/api/v1",
        )
    if provider == "groq":
        if settings.groq_api_key is None:
            return None
        return LLMRoute(
            provider="groq",
            model=_strip_provider_prefix(model, "groq"),
            api_key=settings.groq_api_key.get_secret_value(),
            base_url="https://api.groq.com/openai/v1",
        )
    if provider == "github_models":
        token = settings.github_models_token or settings.github_token
        if token is None:
            return None
        return LLMRoute(
            provider="github_models",
            model=_strip_provider_prefix(model, "github_models"),
            api_key=token.get_secret_value(),
            base_url="https://models.inference.ai.azure.com",
        )
    return LLMRoute(
        provider="ollama",
        model=_strip_provider_prefix(model, "ollama"),
        api_key="ollama",
        base_url=f"{settings.ollama_base_url.rstrip('/')}/v1",
    )


def build_routes_from_settings(settings: Settings) -> list[LLMRoute]:
    """Build ordered list of configured free-tier LLM routes from Settings."""
    candidates: list[tuple[LLMProvider, str]] = [
        (settings.llm_primary_provider, settings.llm_primary_model),
        (settings.llm_fallback_provider, settings.llm_fallback_model),
    ]

    routes: list[LLMRoute] = []
    seen: set[tuple[str, str]] = set()
    for provider, model in candidates:
        if (provider, model) in seen:
            continue
        seen.add((provider, model))
        route = _build_single_route(settings, provider, model)
        if route is not None:
            routes.append(route)

    return routes


class FreeTierLLMRouter:
    """Multi-provider LLM router with role-based model routing and fallback on 429/5xx."""

    def __init__(
        self,
        routes: list[LLMRoute],
        *,
        role_routes: dict[TaskRole, list[LLMRoute]] | None = None,
        timeout_seconds: float = 45.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.routes = routes
        self._role_routes = role_routes or {}
        self._timeout = timeout_seconds
        self._transport = transport

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        *,
        transport: httpx.BaseTransport | None = None,
    ) -> FreeTierLLMRouter:
        """Instantiate router from Settings, including fast/critic task-role routes."""
        base_routes = build_routes_from_settings(settings)
        role_routes: dict[TaskRole, list[LLMRoute]] = {}

        if settings.llm_fast_provider is not None:
            fast_route = _build_single_route(
                settings, settings.llm_fast_provider, settings.llm_fast_model
            )
            if fast_route is not None:
                merged = [fast_route] + [
                    r
                    for r in base_routes
                    if (r.provider, r.model) != (fast_route.provider, fast_route.model)
                ]
                role_routes["triage"] = merged
                role_routes["critic"] = merged

        if settings.llm_critic_provider is not None and settings.llm_critic_model:
            critic_route = _build_single_route(
                settings, settings.llm_critic_provider, settings.llm_critic_model
            )
            if critic_route is not None:
                role_routes["critic"] = [critic_route] + [
                    r
                    for r in base_routes
                    if (r.provider, r.model) != (critic_route.provider, critic_route.model)
                ]

        return cls(
            routes=base_routes,
            role_routes=role_routes,
            timeout_seconds=float(settings.llm_timeout_seconds),
            transport=transport,
        )

    def has_routes(self) -> bool:
        """Return True if at least one LLM route is configured."""
        return len(self.routes) > 0 or any(self._role_routes.values())

    def routes_for_role(self, task_role: TaskRole) -> list[LLMRoute]:
        """Return ordered routes tailored for `task_role`."""
        return self._role_routes.get(task_role) or self.routes

    def chat(
        self,
        messages: list[ChatMessage],
        *,
        tools: list[ToolSpec] | None = None,
        json_mode: bool = False,
        temperature: float = 0.1,
        task_role: TaskRole = "default",
    ) -> LLMResponse:
        """Invoke role-appropriate LLM route and fall back cleanly on rate limits or errors."""
        active_routes = self.routes_for_role(task_role)
        if not active_routes:
            raise LLMRouterError("No LLM routes configured with valid credentials.")

        errors: list[str] = []
        for route in active_routes:
            start = time.perf_counter()
            try:
                if route.provider == "gemini":
                    resp = self._call_gemini(
                        route, messages, tools=tools, json_mode=json_mode, temperature=temperature
                    )
                else:
                    resp = self._call_openai_compatible(
                        route, messages, tools=tools, json_mode=json_mode, temperature=temperature
                    )
                resp.latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
                return resp
            except Exception as exc:
                reason = f"{route.provider}/{route.model}: {exc}"
                logger.warning("LLM route failed, trying fallback (%s)", reason)
                errors.append(reason)

        raise LLMRouterError("All LLM routes failed: " + " | ".join(errors))

    def _call_openai_compatible(
        self,
        route: LLMRoute,
        messages: list[ChatMessage],
        *,
        tools: list[ToolSpec] | None,
        json_mode: bool,
        temperature: float,
    ) -> LLMResponse:
        base_url = (route.base_url or "").rstrip("/")
        url = f"{base_url}/chat/completions"

        oai_messages: list[dict[str, Any]] = []
        for msg in messages:
            entry: dict[str, Any] = {"role": msg.role, "content": msg.content}
            if msg.role == "assistant" and msg.tool_calls:
                entry["tool_calls"] = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": json.dumps(tc.arguments),
                        },
                    }
                    for tc in msg.tool_calls
                ]
            if msg.role == "tool":
                entry["tool_call_id"] = msg.tool_call_id or ""
                if msg.name:
                    entry["name"] = msg.name
            oai_messages.append(entry)

        payload: dict[str, Any] = {
            "model": route.model,
            "messages": oai_messages,
            "temperature": temperature,
        }
        if tools:
            payload["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.parameters,
                    },
                }
                for t in tools
            ]
        elif json_mode and route.provider != "openrouter":
            payload["response_format"] = {"type": "json_object"}

        headers = {"Content-Type": "application/json"}
        if route.api_key:
            headers["Authorization"] = f"Bearer {route.api_key}"
        if route.provider == "openrouter":
            headers["HTTP-Referer"] = "https://github.com/Laczko77/codeguard"
            headers["X-Title"] = "CodeGuard AI"

        with httpx.Client(timeout=self._timeout, transport=self._transport) as client:
            response = client.post(url, json=payload, headers=headers)
            response.raise_for_status()
            data = response.json()

        choice = (data.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        raw_tool_calls = message.get("tool_calls") or []
        parsed_calls: list[ToolCall] = []
        for tc in raw_tool_calls:
            fn = tc.get("function") or {}
            raw_args = fn.get("arguments") or "{}"
            args_dict: dict[str, Any]
            if isinstance(raw_args, str):
                try:
                    loaded = json.loads(raw_args)
                    args_dict = loaded if isinstance(loaded, dict) else {}
                except json.JSONDecodeError:
                    args_dict = {}
            elif isinstance(raw_args, dict):
                args_dict = raw_args
            else:
                args_dict = {}
            parsed_calls.append(
                ToolCall(
                    id=str(tc.get("id") or f"call_{uuid.uuid4().hex[:8]}"),
                    name=str(fn.get("name") or ""),
                    arguments=args_dict,
                )
            )

        usage = data.get("usage") or {}
        return LLMResponse(
            content=str(message.get("content") or ""),
            tool_calls=parsed_calls,
            provider=route.provider,
            model=route.model,
            prompt_tokens=int(usage.get("prompt_tokens") or 0),
            completion_tokens=int(usage.get("completion_tokens") or 0),
            total_tokens=int(usage.get("total_tokens") or 0),
        )

    def _call_gemini(
        self,
        route: LLMRoute,
        messages: list[ChatMessage],
        *,
        tools: list[ToolSpec] | None,
        json_mode: bool,
        temperature: float,
    ) -> LLMResponse:
        base_url = (route.base_url or "https://generativelanguage.googleapis.com/v1beta").rstrip(
            "/"
        )
        url = f"{base_url}/models/{route.model}:generateContent"

        system_parts: list[str] = []
        contents: list[dict[str, Any]] = []
        for msg in messages:
            if msg.role == "system":
                if msg.content:
                    system_parts.append(msg.content)
                continue
            if msg.role == "tool":
                contents.append(
                    {
                        "role": "user",
                        "parts": [
                            {
                                "functionResponse": {
                                    "name": msg.name or "tool",
                                    "response": {"result": msg.content},
                                }
                            }
                        ],
                    }
                )
                continue

            parts: list[dict[str, Any]] = []
            if msg.content:
                parts.append({"text": msg.content})
            for tc in msg.tool_calls:
                parts.append({"functionCall": {"name": tc.name, "args": tc.arguments}})
            gemini_role = "model" if msg.role == "assistant" else "user"
            contents.append({"role": gemini_role, "parts": parts or [{"text": ""}]})

        generation_config: dict[str, Any] = {"temperature": temperature}
        if json_mode and not tools:
            generation_config["responseMimeType"] = "application/json"

        payload: dict[str, Any] = {
            "contents": contents,
            "generationConfig": generation_config,
        }
        if system_parts:
            payload["systemInstruction"] = {"parts": [{"text": "\n\n".join(system_parts)}]}
        if tools:
            payload["tools"] = [
                {
                    "functionDeclarations": [
                        {
                            "name": t.name,
                            "description": t.description,
                            "parameters": t.parameters,
                        }
                        for t in tools
                    ]
                }
            ]

        headers = {"Content-Type": "application/json"}
        if route.api_key:
            headers["x-goog-api-key"] = route.api_key

        with httpx.Client(timeout=self._timeout, transport=self._transport) as client:
            response = client.post(url, json=payload, headers=headers)
            response.raise_for_status()
            data = response.json()

        candidates = data.get("candidates") or []
        content_parts = (
            ((candidates[0].get("content") or {}).get("parts") or [])
            if candidates
            else []
        )

        text_chunks: list[str] = []
        parsed_calls: list[ToolCall] = []
        for part in content_parts:
            if part.get("thought") is True:
                continue
            if isinstance(part.get("text"), str):
                text_chunks.append(part["text"])
            fn_call = part.get("functionCall")
            if isinstance(fn_call, dict):
                raw_args = fn_call.get("args")
                parsed_calls.append(
                    ToolCall(
                        id=f"gemini_{uuid.uuid4().hex[:8]}",
                        name=str(fn_call.get("name") or ""),
                        arguments=raw_args if isinstance(raw_args, dict) else {},
                    )
                )

        usage = data.get("usageMetadata") or {}
        prompt_tokens = int(usage.get("promptTokenCount") or 0)
        completion_tokens = int(usage.get("candidatesTokenCount") or 0)
        total_tokens = int(usage.get("totalTokenCount") or (prompt_tokens + completion_tokens))

        return LLMResponse(
            content="\n".join(text_chunks).strip(),
            tool_calls=parsed_calls,
            provider=route.provider,
            model=route.model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
        )
