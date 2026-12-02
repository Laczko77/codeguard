"""Tests for Phase 3: Model Routing, Compression, KPI Audit, QLoRA Fine-tuning, and GitLab."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import httpx
from fastapi.testclient import TestClient

from codeguard.cli import main
from codeguard.config import Settings
from codeguard.evals.kpi_audit import run_kpi_audit
from codeguard.finetune.ab_benchmark import format_ab_report_markdown, run_ab_benchmark
from codeguard.finetune.dataset_export import export_training_jsonl
from codeguard.finetune.trainer_config import QLoRAConfig, generate_ollama_modelfile
from codeguard.gitlab.client import GitLabClient
from codeguard.llm.router import ChatMessage, FreeTierLLMRouter
from codeguard.prompts.compressor import compress_sanitized_files, compress_text_context
from codeguard.safety.sanitizer import SanitizedDiffFile
from codeguard.server.app import create_app
from codeguard.server.queue import InMemoryAsyncQueue


def test_task_role_routing_and_prompt_compression() -> None:
    calls: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append((request.url.host, request.url.path))
        if "api.groq.com" in request.url.host:
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": "fast-ok"}}]},
            )
        return httpx.Response(
            200,
            json={"candidates": [{"content": {"parts": [{"text": "primary-ok"}]}}]},
        )

    settings = Settings(
        _env_file=None,
        gemini_api_key="gem-key",
        groq_api_key="groq-key",
        llm_fast_provider="groq",
        llm_fast_model="groq/llama-3.1-8b-instant",
        llm_critic_provider="ollama",
        llm_critic_model="codeguard-critic:7b",
    )
    router = FreeTierLLMRouter.from_settings(settings, transport=httpx.MockTransport(handler))

    triage_resp = router.chat(
        [ChatMessage(role="user", content="triage")],
        task_role="triage",
    )
    assert triage_resp.provider == "groq"

    reviewer_resp = router.chat(
        [ChatMessage(role="user", content="review")],
        task_role="reviewer",
    )
    assert reviewer_resp.provider == "gemini"

    # Prompt compression shrinks huge contexts cleanly
    long_text = "line\n\n\n" * 1000
    compressed_text = compress_text_context(long_text, max_chars=400)
    assert len(compressed_text) <= 450
    assert "[compressed middle context]" in compressed_text

    big_patch = "\n".join([" context line"] * 200 + ["+buggy_call()"])
    big_file = SanitizedDiffFile(
        path="src/large.py",
        status="modified",
        additions=1,
        deletions=0,
        wrapped_patch_xml=f"<untrusted_diff>\n{big_patch}\n</untrusted_diff>",
        sanitized_patch=big_patch,
    )
    comp_files, stats = compress_sanitized_files([big_file], max_total_chars=1200)
    assert stats.compressed_chars < stats.original_chars
    assert "+buggy_call()" in comp_files[0].sanitized_patch


def test_kpi_audit_passes_prd_targets(capsys: object) -> None:
    report = run_kpi_audit()
    assert report.precision >= 0.80
    assert report.bug_recall >= 0.80
    assert report.false_positive_rate < 0.15
    assert report.doc_sync_accuracy >= 0.85
    assert report.p95_latency_seconds < 60.0
    assert report.avg_cost_usd_per_pr < 0.15
    assert report.passed_all_kpis is True

    assert main(["kpi-audit"]) == 0
    out = capsys.readouterr().out  # type: ignore[attr-defined]
    assert "CodeGuard AI KPI Audit — **PASSED**" in out


def test_finetune_dataset_export_qlora_and_ab_benchmark(tmp_path: Path) -> None:
    leaked_secret = "ghp_" + "LeakedSecretInTrace1234567890"
    trace_id = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"

    def lf_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/traces"):
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "id": trace_id,
                            "input": f"diff with {leaked_secret}",
                            "output": '{"summary":"Good review","findings":[]}',
                            "metadata": {"repo": "acme/demo", "pr_number": 5},
                        },
                        {
                            "id": "bad-trace",
                            "input": "diff 2",
                            "output": '{"summary":"Bad noisy review"}',
                            "metadata": {"repo": "acme/demo", "pr_number": 6},
                        },
                    ]
                },
            )
        return httpx.Response(
            200,
            json={
                "data": [
                    {"traceId": trace_id, "value": 1.0},
                    {"traceId": "bad-trace", "value": 0.0},
                ]
            },
        )

    settings = Settings(
        _env_file=None,
        langfuse_enabled=True,
        langfuse_public_key="pk-lf-1",
        langfuse_secret_key="sk-lf-1",
    )
    stats = export_training_jsonl(
        output_dir=tmp_path / "ft",
        settings=settings,
        task="critic",
        langfuse_transport=httpx.MockTransport(lf_handler),
    )
    assert stats.total_traces_fetched == 2
    # 1 positive Langfuse trace + 36 Golden Dataset bootstrap items = 37
    assert stats.exported_examples == 37
    assert stats.secrets_redacted >= 1

    train_content = Path(stats.train_path).read_text(encoding="utf-8")
    assert leaked_secret not in train_content
    assert "[REDACTED_SECRET]" in train_content
    assert "bad-trace" not in train_content

    qlora_cfg = QLoRAConfig()
    modelfile = generate_ollama_modelfile(qlora_cfg)
    assert "Qwen2.5-Coder-7B" in qlora_cfg.base_model
    assert "FROM ./codeguard-critic-q4_k_m.gguf" in modelfile

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "finetune_qlora.py"
    proc = subprocess.run(
        [sys.executable, str(script_path), "--dry-run"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "QLoRA Dry-Run Configuration" in proc.stdout

    ab_report = run_ab_benchmark()
    assert ab_report.passed_parity_gate is True
    assert ab_report.cost_reduction_pct >= 70.0
    md = format_ab_report_markdown(ab_report)
    assert "A/B Fine-Tuning Benchmark" in md


def test_gitlab_client_and_webhook_endpoint() -> None:
    def gl_handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path.endswith("/merge_requests/15/changes"):
            return httpx.Response(
                200,
                json={
                    "title": "Fix auth",
                    "description": "Checks token",
                    "target_branch": "main",
                    "source_branch": "fix/auth",
                    "author": {"username": "gl_dev"},
                    "diff_refs": {"base_sha": "111", "head_sha": "222"},
                    "changes": [
                        {
                            "old_path": "auth.py",
                            "new_path": "auth.py",
                            "new_file": False,
                            "deleted_file": False,
                            "diff": "@@ -1,1 +1,2 @@\n def auth():\n+    return True\n",
                        }
                    ],
                },
            )
        if request.method == "POST" and request.url.path.endswith("/notes"):
            return httpx.Response(201, json={"id": 888})
        return httpx.Response(404)

    with GitLabClient(token="glpat-test", transport=httpx.MockTransport(gl_handler)) as gl:
        ctx = gl.get_mr_context("group/repo", 15)
        assert ctx.metadata.pr_number == 15
        assert ctx.parsed_diff.files[0].path == "auth.py"
        note_id = gl.post_mr_note("group/repo", 15, "Summary note")
        assert note_id == 888

    settings = Settings(_env_file=None, gitlab_webhook_token="gl-secret")
    queue = InMemoryAsyncQueue()
    app = create_app(settings=settings, queue=queue)
    client = TestClient(app)

    mr_payload = {
        "project": {"path_with_namespace": "group/repo"},
        "user": {"username": "gl_dev"},
        "object_attributes": {
            "iid": 15,
            "action": "open",
            "title": "Fix auth",
            "description": "",
            "target_branch": "main",
            "source_branch": "fix/auth",
            "last_commit": {"id": "222"},
        },
    }

    bad_resp = client.post(
        "/webhooks/gitlab",
        json=mr_payload,
        headers={"X-Gitlab-Event": "Merge Request Hook", "X-Gitlab-Token": "wrong"},
    )
    assert bad_resp.status_code == 401

    ok_resp = client.post(
        "/webhooks/gitlab",
        json=mr_payload,
        headers={"X-Gitlab-Event": "Merge Request Hook", "X-Gitlab-Token": "gl-secret"},
    )
    assert ok_resp.status_code == 202
    assert ok_resp.json()["platform"] == "gitlab"
    assert ok_resp.json()["queue_size"] == 1
