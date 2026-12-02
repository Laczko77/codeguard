"""Unit and end-to-end tests for Epic 1.4: Prompts, LLM Router, Schemas, Tools, MVP Agent."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
from jinja2 import UndefinedError

from codeguard.agents.schemas import (
    DocDriftItem,
    PRReviewOutput,
    ReviewFinding,
    validate_and_filter_review_output,
)
from codeguard.agents.tools import AgentToolset, ToolBudgetExceededError, ToolContext
from codeguard.config import Settings
from codeguard.llm.router import (
    ChatMessage,
    FreeTierLLMRouter,
    LLMRouterError,
)
from codeguard.prompts.loader import load_prompt, render_prompt
from codeguard.rag.embeddings import DeterministicHashEmbedder
from codeguard.rag.indexer import RepositoryIndexer
from codeguard.rag.store import QdrantRAGStore
from codeguard.runner import run_pr_review


def test_versioned_prompt_loader_and_strict_render() -> None:
    tpl = load_prompt("mvp_reviewer", version="v1")
    assert tpl.version == "1.0.0"

    sys_p, user_p = render_prompt(
        tpl,
        repo="acme/app",
        pr_number=7,
        review_mode="full",
        enable_nit=False,
        max_comments=5,
        wrapped_title_xml="<untrusted_pr_title>Add login</untrusted_pr_title>",
        wrapped_body_xml="<untrusted_pr_description>Details</untrusted_pr_description>",
        files=[],
    )
    assert "enable_nit=False" in sys_p
    assert "acme/app | PR #7" in user_p

    with pytest.raises(UndefinedError):
        render_prompt(tpl, repo="acme/app")


def test_pydantic_output_filter_rules() -> None:
    findings = [
        ReviewFinding(
            file_path="a.py",
            line_number=1,
            severity="NIT",
            category="style",
            issue_description="Rename variable x to user_id",
            evidence_quote="x = 1",
            confidence_score=0.99,
        ),
        ReviewFinding(
            file_path="b.py",
            line_number=10,
            severity="HIGH",
            category="logic",
            issue_description="Low confidence speculative bug",
            evidence_quote="return None",
            confidence_score=0.60,
        ),
        *[
            ReviewFinding(
                file_path=f"f{i}.py",
                line_number=i + 2,
                severity="MEDIUM",
                category="maintainability",
                issue_description=f"Medium issue number {i}",
                evidence_quote=f"code_{i}",
                confidence_score=0.80 + i * 0.01,
            )
            for i in range(5)
        ],
        ReviewFinding(
            file_path="sec.py",
            line_number=42,
            severity="CRITICAL",
            category="security",
            issue_description="SQL injection via string interpolation",
            evidence_quote='cursor.execute(f"SELECT * FROM users WHERE id={uid}")',
            suggested_fix='cursor.execute("SELECT * FROM users WHERE id = %s", (uid,))',
            confidence_score=0.95,
        ),
    ]
    raw = PRReviewOutput(
        summary="Summary text",
        risk_level="CRITICAL",
        findings=findings,
        doc_drifts=[
            DocDriftItem(
                doc_path="README.md",
                related_code_path="sec.py",
                drift_description="Docs still mention old parameter name",
                confidence_score=0.85,
            ),
            DocDriftItem(
                doc_path="NOTES.md",
                related_code_path="sec.py",
                drift_description="Speculative drift",
                confidence_score=0.50,
            ),
        ],
    )

    filtered = validate_and_filter_review_output(
        raw, confidence_threshold=0.75, enable_nit=False, max_comments=5
    )
    assert len(filtered.findings) == 5
    assert filtered.findings[0].severity == "CRITICAL"
    assert all(f.severity != "NIT" for f in filtered.findings)
    assert all(f.confidence_score >= 0.75 for f in filtered.findings)
    assert len(filtered.doc_drifts) == 1


def test_llm_router_fallback_on_429_rate_limit() -> None:
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.host)
        if "generativelanguage.googleapis.com" in request.url.host:
            return httpx.Response(429, json={"error": {"message": "Rate limit exceeded"}})
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": '{"summary":"ok","risk_level":"LOW"}'}}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 8, "total_tokens": 20},
            },
        )

    settings = Settings(
        _env_file=None,
        llm_primary_provider="gemini",
        llm_fallback_provider="groq",
        gemini_api_key="gem-key",
        groq_api_key="groq-key",
    )
    router = FreeTierLLMRouter.from_settings(settings, transport=httpx.MockTransport(handler))
    resp = router.chat([ChatMessage(role="user", content="Hello")], json_mode=True)

    assert calls == ["generativelanguage.googleapis.com", "api.groq.com"]
    assert resp.provider == "groq"
    assert resp.total_tokens == 20

    def all_fail(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text="Unavailable")

    failing_router = FreeTierLLMRouter.from_settings(
        settings, transport=httpx.MockTransport(all_fail)
    )
    with pytest.raises(LLMRouterError):
        failing_router.chat([ChatMessage(role="user", content="Hello")])


def test_openrouter_fallback_route_builds_and_headers() -> None:
    captured_headers: dict[str, str] = {}
    captured_models: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if "generativelanguage.googleapis.com" in request.url.host:
            return httpx.Response(429, text="rate limit")
        captured_headers.update(dict(request.headers))
        payload = json.loads(request.content.decode("utf-8"))
        captured_models.append(str(payload.get("model")))
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": '{"summary":"or-ok","risk_level":"LOW"}'}}],
                "usage": {"total_tokens": 15},
            },
        )

    settings = Settings(
        _env_file=None,
        llm_primary_provider="gemini",
        llm_primary_model="gemini/gemini-3.5-flash-lite",
        llm_fallback_provider="openrouter",
        llm_fallback_model="openrouter/google/gemma-4-26b-a4b-it:free",
        gemini_api_key="gem-key",
        openrouter_api_key="sk-or-test",
    )
    router = FreeTierLLMRouter.from_settings(settings, transport=httpx.MockTransport(handler))
    resp = router.chat([ChatMessage(role="user", content="Hello")], json_mode=True)

    assert resp.provider == "openrouter"
    assert captured_models == ["google/gemma-4-26b-a4b-it:free"]
    assert captured_headers.get("x-title") == "CodeGuard AI"


def test_agent_toolset_rag_and_iteration_budget(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    (repo / "docs").mkdir(parents=True)
    (repo / "src" / "db.py").write_text(
        "DB_PASS = 'secret_val_1234'\ndef get_user(uid: str):\n    return uid\n",
        encoding="utf-8",
    )
    (repo / "docs" / "api.md").write_text(
        "# Users API\nEndpoint `/users/{id}` expects integer ID.\n",
        encoding="utf-8",
    )

    store = QdrantRAGStore.from_settings(
        Settings(_env_file=None),
        embedder=DeterministicHashEmbedder(),
        in_memory=True,
    )
    RepositoryIndexer(store).index_repository(repo)

    toolset = AgentToolset(
        context=ToolContext(
            repo_root=repo,
            rag_store=store,
            static_analysis_output="src/db.py:1: unused import",
        ),
        max_iterations=4,
    )

    file_out = toolset.execute("get_file_content", {"path": "src/db.py"})
    assert "secret_val_1234" not in file_out
    assert "[REDACTED_SECRET]" in file_out

    traversal_out = toolset.execute("get_file_content", {"path": "../../etc/passwd"})
    assert "forbidden" in traversal_out.lower()

    code_out = toolset.execute("search_codebase", {"query": "get_user"})
    assert "get_user" in code_out

    doc_out = toolset.execute("search_docs", {"query": "Users API integer ID"})
    assert "Users API" in doc_out

    with pytest.raises(ToolBudgetExceededError):
        toolset.execute("get_static_analysis_output", {})


def test_mvp_review_end_to_end_with_tools_and_doc_sync(tmp_path: Path) -> None:
    repo = tmp_path / "demo_repo"
    (repo / "src").mkdir(parents=True)
    (repo / "src" / "users.py").write_text(
        "def find_user(conn, username: str):\n"
        '    return conn.execute(f"SELECT * FROM users WHERE name = \'{username}\'")\n',
        encoding="utf-8",
    )
    (repo / "README.md").write_text(
        "# Demo\nCall `find_user(conn, user_id)` with integer ID.\n",
        encoding="utf-8",
    )

    diff_file = tmp_path / "pr.diff"
    diff_file.write_text(
        "diff --git a/src/users.py b/src/users.py\n"
        "--- a/src/users.py\n"
        "+++ b/src/users.py\n"
        "@@ -1,2 +1,2 @@\n"
        " def find_user(conn, username: str):\n"
        "-    return conn.execute(\"SELECT * FROM users WHERE name = ?\", (username,))\n"
        "+    return conn.execute(f\"SELECT * FROM users WHERE name = '{username}'\")\n",
        encoding="utf-8",
    )

    store = QdrantRAGStore.from_settings(
        Settings(_env_file=None),
        embedder=DeterministicHashEmbedder(),
        in_memory=True,
    )
    RepositoryIndexer(store).index_repository(repo)

    turn = 0

    def gemini_mock(request: httpx.Request) -> httpx.Response:
        nonlocal turn
        turn += 1
        if turn == 1:
            return httpx.Response(
                200,
                json={
                    "candidates": [
                        {
                            "content": {
                                "parts": [
                                    {
                                        "functionCall": {
                                            "name": "search_docs",
                                            "args": {"query": "find_user"},
                                        }
                                    }
                                ]
                            }
                        }
                    ],
                    "usageMetadata": {
                        "promptTokenCount": 100,
                        "candidatesTokenCount": 20,
                        "totalTokenCount": 120,
                    },
                },
            )

        review_json = {
            "summary": (
                "Critical SQL injection introduced in `find_user`, "
                "and README is out of sync."
            ),
            "risk_level": "CRITICAL",
            "findings": [
                {
                    "file_path": "src/users.py",
                    "line_number": 2,
                    "severity": "CRITICAL",
                    "category": "security",
                    "issue_description": (
                        "Unsanitized string interpolation in SQL query allows SQL injection."
                    ),
                    "evidence_quote": (
                        "return conn.execute("
                        "f\"SELECT * FROM users WHERE name = '{username}'\")"
                    ),
                    "suggested_fix": (
                        'return conn.execute("SELECT * FROM users WHERE name = ?", (username,))'
                    ),
                    "confidence_score": 0.96,
                }
            ],
            "doc_drifts": [
                {
                    "doc_path": "README.md",
                    "related_code_path": "src/users.py",
                    "drift_description": (
                        "README documents parameter `user_id` (integer), "
                        "but code uses `username: str`."
                    ),
                    "suggested_update": "Call `find_user(conn, username)` with string username.",
                    "confidence_score": 0.90,
                }
            ],
        }
        return httpx.Response(
            200,
            json={
                "candidates": [{"content": {"parts": [{"text": json.dumps(review_json)}]}}],
                "usageMetadata": {
                    "promptTokenCount": 150,
                    "candidatesTokenCount": 80,
                    "totalTokenCount": 230,
                },
            },
        )

    settings = Settings(
        _env_file=None,
        gemini_api_key="gem-test-key",
        agent_architecture="single_agent",
    )
    router = FreeTierLLMRouter.from_settings(settings, transport=httpx.MockTransport(gemini_mock))

    result = run_pr_review(
        settings=settings,
        diff_file=diff_file,
        llm_router=router,
        tool_context=ToolContext(repo_root=repo, rag_store=store),
    )

    assert result.status == "completed"
    assert result.exit_code == 0
    assert result.review_result is not None
    assert result.review_result.iterations == 2
    assert result.review_result.tool_calls_executed == ["search_docs"]
    assert result.review_result.total_tokens == 350
    assert result.review_result.review_output.risk_level == "CRITICAL"
    assert len(result.review_result.review_output.findings) == 1
    assert result.review_result.review_output.findings[0].severity == "CRITICAL"
    assert len(result.review_result.review_output.doc_drifts) == 1
    assert result.review_result.review_output.doc_drifts[0].doc_path == "README.md"
