"""Unit and integration tests for Epic 2.1: 4-node LangGraph Multi-Agent architecture."""

from __future__ import annotations

import json
from pathlib import Path

import httpx

from codeguard.agents.graph import MultiAgentReviewOrchestrator, deterministic_critic_filter
from codeguard.agents.tools import ToolContext
from codeguard.config import Settings
from codeguard.github.client import PRMetadata
from codeguard.github.diff import parse_unified_diff
from codeguard.github.filter import filter_pr_diff
from codeguard.llm.router import FreeTierLLMRouter
from codeguard.rag.embeddings import DeterministicHashEmbedder
from codeguard.rag.indexer import RepositoryIndexer
from codeguard.rag.store import QdrantRAGStore
from codeguard.runner import run_pr_review
from codeguard.safety.sanitizer import sanitize_filtered_diff

MULTI_AGENT_DIFF = """\
diff --git a/src/orders.py b/src/orders.py
index 1111111..2222222 100644
--- a/src/orders.py
+++ b/src/orders.py
@@ -1,4 +1,6 @@
-def get_order(conn, order_id: int):
-    return conn.execute("SELECT * FROM orders WHERE id = ?", (order_id,))
+def get_order(conn, order_ref: str):
+    unused_var = 1
+    return conn.execute(f"SELECT * FROM orders WHERE ref = '{order_ref}'")
"""


def test_deterministic_critic_filters_hallucinations_dupes_and_linter_overlap() -> None:
    filtered = filter_pr_diff(parse_unified_diff(MULTI_AGENT_DIFF))
    sanitized = sanitize_filtered_diff(title="Update orders", body="", filtered_diff=filtered)

    raw_findings = [
        # Valid high-severity SQLi
        {
            "file_path": "src/orders.py",
            "line_number": 3,
            "severity": "CRITICAL",
            "category": "security",
            "issue_description": "SQL injection via f-string.",
            "evidence_quote": (
                "return conn.execute(f\"SELECT * FROM orders WHERE ref = '{order_ref}'\")"
            ),
            "suggested_fix": (
                'return conn.execute("SELECT * FROM orders WHERE ref = ?", (order_ref,))'
            ),
            "confidence_score": 0.95,
        },
        # Duplicate at same file/line with lower severity -> should be dropped
        {
            "file_path": "src/orders.py",
            "line_number": 3,
            "severity": "MEDIUM",
            "category": "maintainability",
            "issue_description": "Duplicate lower-severity warning.",
            "evidence_quote": (
                "return conn.execute(f\"SELECT * FROM orders WHERE ref = '{order_ref}'\")"
            ),
            "confidence_score": 0.85,
        },
        # Overlaps with static analysis (src/orders.py:2) -> should be dropped
        {
            "file_path": "src/orders.py",
            "line_number": 2,
            "severity": "MEDIUM",
            "category": "maintainability",
            "issue_description": "Unused variable unused_var.",
            "evidence_quote": "unused_var = 1",
            "confidence_score": 0.90,
        },
        # Hallucinated evidence quote -> should be dropped
        {
            "file_path": "src/orders.py",
            "line_number": 1,
            "severity": "HIGH",
            "category": "logic",
            "issue_description": "Fabricated bug.",
            "evidence_quote": "non_existent_call_xyz()",
            "confidence_score": 0.92,
        },
    ]

    kept_findings, _ = deterministic_critic_filter(
        raw_findings=raw_findings,
        raw_doc_drifts=[],
        sanitized_payload=sanitized,
        code_context="",
        static_analysis_output="src/orders.py:2: F841 unused_var",
        confidence_threshold=0.75,
        enable_nit=False,
    )
    assert len(kept_findings) == 1
    assert kept_findings[0].severity == "CRITICAL"


def test_langgraph_4_agent_pipeline_end_to_end(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    (repo / "docs").mkdir(parents=True)
    (repo / "src" / "orders.py").write_text(
        "def get_order(conn, order_ref: str):\n"
        '    return conn.execute(f"SELECT * FROM orders WHERE ref = \'{order_ref}\'")\n',
        encoding="utf-8",
    )
    (repo / "README.md").write_text(
        "# Orders\nUse `get_order(conn, order_id: int)`.\n",
        encoding="utf-8",
    )

    store = QdrantRAGStore.from_settings(
        Settings(_env_file=None),
        embedder=DeterministicHashEmbedder(),
        in_memory=True,
    )
    RepositoryIndexer(store).index_repository(repo)

    diff_file = tmp_path / "pr.diff"
    diff_file.write_text(MULTI_AGENT_DIFF, encoding="utf-8")

    stage_calls = 0

    def multi_agent_llm(request: httpx.Request) -> httpx.Response:
        nonlocal stage_calls
        stage_calls += 1
        payload_text = request.content.decode("utf-8")

        # 1. Triage & Context Agent
        if "Triage & Context Agent" in payload_text:
            body = {
                "triage_notes": "Changes SQL query signature in src/orders.py.",
                "code_queries": ["get_order"],
                "doc_queries": ["Orders get_order"],
                "files_to_inspect": ["src/orders.py"],
            }
        # 2. Code & Security Reviewer Agent (emits 1 real bug + 1 weak false positive)
        elif "Code & Security Reviewer Agent" in payload_text:
            body = {
                "summary": "SQL injection in get_order.",
                "risk_level": "CRITICAL",
                "findings": [
                    {
                        "file_path": "src/orders.py",
                        "line_number": 3,
                        "severity": "CRITICAL",
                        "category": "security",
                        "issue_description": "SQL injection via f-string.",
                        "evidence_quote": (
                            "return conn.execute("
                            "f\"SELECT * FROM orders WHERE ref = '{order_ref}'\")"
                        ),
                        "suggested_fix": (
                            '    return conn.execute("SELECT * FROM orders WHERE ref = ?", '
                            "(order_ref,))"
                        ),
                        "confidence_score": 0.96,
                    },
                    {
                        "file_path": "src/orders.py",
                        "line_number": 1,
                        "severity": "HIGH",
                        "category": "logic",
                        "issue_description": "Weak speculative concern.",
                        "evidence_quote": "def get_order(conn, order_ref: str):",
                        "confidence_score": 0.78,
                    },
                ],
            }
        # 3. Doc-Sync Agent
        elif "Doc-Sync Agent" in payload_text:
            body = {
                "doc_drifts": [
                    {
                        "doc_path": "README.md",
                        "related_code_path": "src/orders.py",
                        "drift_description": (
                            "README still documents `order_id: int` instead of `order_ref: str`."
                        ),
                        "suggested_update": "Use `get_order(conn, order_ref: str)`.",
                        "confidence_score": 0.91,
                    }
                ]
            }
        # 4. Critic & Deduplicator Agent (drops the weak speculative finding!)
        else:
            body = {
                "summary": "Critical SQL injection and README drift in `get_order`.",
                "risk_level": "CRITICAL",
                "findings": [
                    {
                        "file_path": "src/orders.py",
                        "line_number": 3,
                        "severity": "CRITICAL",
                        "category": "security",
                        "issue_description": "SQL injection via f-string.",
                        "evidence_quote": (
                            "return conn.execute("
                            "f\"SELECT * FROM orders WHERE ref = '{order_ref}'\")"
                        ),
                        "suggested_fix": (
                            '    return conn.execute("SELECT * FROM orders WHERE ref = ?", '
                            "(order_ref,))"
                        ),
                        "confidence_score": 0.96,
                    }
                ],
                "doc_drifts": [
                    {
                        "doc_path": "README.md",
                        "related_code_path": "src/orders.py",
                        "drift_description": (
                            "README still documents `order_id: int` instead of `order_ref: str`."
                        ),
                        "suggested_update": "Use `get_order(conn, order_ref: str)`.",
                        "confidence_score": 0.91,
                    }
                ],
            }

        return httpx.Response(
            200,
            json={
                "candidates": [{"content": {"parts": [{"text": json.dumps(body)}]}}],
                "usageMetadata": {
                    "promptTokenCount": 50,
                    "candidatesTokenCount": 25,
                    "totalTokenCount": 75,
                },
            },
        )

    settings = Settings(_env_file=None, gemini_api_key="gem-key")
    router = FreeTierLLMRouter.from_settings(
        settings, transport=httpx.MockTransport(multi_agent_llm)
    )

    res = run_pr_review(
        settings=settings,
        diff_file=diff_file,
        dry_run=True,
        llm_router=router,
        tool_context=ToolContext(
            repo_root=repo,
            rag_store=store,
            static_analysis_output="src/orders.py:2: F841 unused_var",
        ),
    )

    assert res.status == "completed"
    assert res.review_result is not None
    assert res.review_result.architecture == "multi_agent"
    assert res.review_result.agent_trace == [
        "triage_context",
        "code_security_reviewer",
        "doc_sync_agent",
        "critic_deduplicator",
    ]
    assert res.review_result.iterations == 4
    assert res.review_result.iterations <= settings.max_agent_iterations
    assert len(res.review_result.review_output.findings) == 1
    assert res.review_result.review_output.findings[0].severity == "CRITICAL"
    assert len(res.review_result.review_output.doc_drifts) == 1
    assert stage_calls == 4


def test_langgraph_stops_at_max_iterations_budget() -> None:
    filtered = filter_pr_diff(parse_unified_diff(MULTI_AGENT_DIFF))
    sanitized = sanitize_filtered_diff(title="Test", body="", filtered_diff=filtered)

    def mock_llm(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {"text": json.dumps({"triage_notes": "ok", "summary": "ok"})}
                            ]
                        }
                    }
                ],
                "usageMetadata": {"totalTokenCount": 10},
            },
        )

    settings = Settings(_env_file=None, gemini_api_key="gem-key", max_agent_iterations=2)
    router = FreeTierLLMRouter.from_settings(settings, transport=httpx.MockTransport(mock_llm))
    orchestrator = MultiAgentReviewOrchestrator(settings=settings, llm_router=router)
    result = orchestrator.review(
        metadata=PRMetadata(repo="acme/demo", pr_number=1),
        sanitized_payload=sanitized,
        review_mode="full",
    )
    assert result.iterations <= 2
    assert "critic_deduplicator:deterministic" in result.agent_trace
