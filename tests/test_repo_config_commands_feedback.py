"""Tests for Epic 2.4: .codeguard.yaml, interactive PR commands, and Langfuse feedback loop."""

from __future__ import annotations

import json
from pathlib import Path

import httpx

from codeguard.agents.tools import ToolContext
from codeguard.config import Settings
from codeguard.github.commands import (
    handle_pr_command,
    load_pr_comment_event,
    parse_pr_command,
)
from codeguard.llm.router import FreeTierLLMRouter
from codeguard.observability.feedback import (
    collect_pr_feedback,
    extract_trace_id_from_comment,
)
from codeguard.repo_config import RepoConfig, load_repo_config
from codeguard.runner import run_pr_review


def test_repo_config_loading_and_invalid_fallback(tmp_path: Path) -> None:
    # Missing file -> defaults
    cfg_missing, warn_missing = load_repo_config(tmp_path)
    assert cfg_missing == RepoConfig()
    assert warn_missing is None

    # Valid .codeguard.yaml
    cfg_file = tmp_path / ".codeguard.yaml"
    cfg_file.write_text(
        "exclude_paths:\n"
        "  - 'legacy/**'\n"
        "custom_rules:\n"
        "  - 'Always validate tenant_id'\n"
        "max_comments: 3\n"
        "min_severity: HIGH\n"
        "doc_sync_enabled: false\n",
        encoding="utf-8",
    )
    cfg_valid, warn_valid = load_repo_config(tmp_path)
    assert warn_valid is None
    assert cfg_valid.exclude_paths == ["legacy/**"]
    assert cfg_valid.max_comments == 3
    assert cfg_valid.min_severity == "HIGH"
    assert cfg_valid.doc_sync_enabled is False
    assert cfg_valid.allows_severity("MEDIUM") is False
    assert cfg_valid.allows_severity("HIGH") is True

    # Invalid YAML syntax -> warning + default fallback
    cfg_file.write_text("max_comments: [unclosed", encoding="utf-8")
    cfg_bad_yaml, warn_bad_yaml = load_repo_config(tmp_path)
    assert cfg_bad_yaml == RepoConfig()
    assert warn_bad_yaml is not None

    # Invalid schema value -> warning + default fallback
    cfg_file.write_text("max_comments: 999\n", encoding="utf-8")
    cfg_bad_schema, warn_bad_schema = load_repo_config(tmp_path)
    assert cfg_bad_schema == RepoConfig()
    assert warn_bad_schema is not None


def test_repo_config_exclude_paths_applied_in_runner(tmp_path: Path) -> None:
    (tmp_path / ".codeguard.yaml").write_text(
        "exclude_paths:\n  - 'legacy/**'\n", encoding="utf-8"
    )
    diff_file = tmp_path / "pr.diff"
    diff_file.write_text(
        "diff --git a/legacy/old.py b/legacy/old.py\n"
        "--- a/legacy/old.py\n"
        "+++ b/legacy/old.py\n"
        "@@ -1,1 +1,1 @@\n"
        "+x = 1\n"
        "diff --git a/src/new.py b/src/new.py\n"
        "--- a/src/new.py\n"
        "+++ b/src/new.py\n"
        "@@ -1,1 +1,1 @@\n"
        "+y = 2\n",
        encoding="utf-8",
    )

    res = run_pr_review(
        settings=Settings(_env_file=None),
        diff_file=diff_file,
        tool_context=ToolContext(repo_root=tmp_path),
    )
    assert res.status == "completed"
    assert res.kept_files == 1
    assert res.excluded_files == 1


def test_interactive_pr_commands_parsing_and_execution(tmp_path: Path) -> None:
    assert parse_pr_command("/codeguard review") == ("review", "")
    assert parse_pr_command("/codeguard doc-update") == ("doc-update", "")
    assert parse_pr_command("/codeguard ignore false positive") == (
        "ignore",
        "false positive",
    )
    assert parse_pr_command("/codeguard explain why is this unsafe?") == (
        "explain",
        "why is this unsafe?",
    )
    assert parse_pr_command("LGTM") is None

    # Plain issue (without pull_request key) must be ignored
    plain_issue = tmp_path / "plain_issue.json"
    plain_issue.write_text(
        json.dumps(
            {
                "action": "created",
                "repository": {"full_name": "acme/demo"},
                "issue": {"number": 5},
                "comment": {"id": 1, "body": "/codeguard review", "user": {"login": "u"}},
            }
        ),
        encoding="utf-8",
    )
    assert load_pr_comment_event(plain_issue) is None

    # PR comment with /codeguard explain
    pr_comment_event = tmp_path / "pr_comment.json"
    pr_comment_event.write_text(
        json.dumps(
            {
                "action": "created",
                "repository": {"full_name": "acme/demo"},
                "issue": {"number": 12, "pull_request": {"url": "https://api.github.com/..."}},
                "comment": {
                    "id": 99,
                    "body": "/codeguard explain SQL injection risk",
                    "user": {"login": "dev1"},
                },
            }
        ),
        encoding="utf-8",
    )
    parsed_cmd = load_pr_comment_event(pr_comment_event)
    assert parsed_cmd is not None
    assert parsed_cmd.command == "explain"
    assert parsed_cmd.pr_number == 12

    posted_replies: list[str] = []

    def gh_handler(request: httpx.Request) -> httpx.Response:
        posted_replies.append(json.loads(request.content.decode("utf-8"))["body"])
        return httpx.Response(201, json={"id": 1001})

    def llm_handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [{"text": "String interpolation lets attackers inject SQL."}]
                        }
                    }
                ]
            },
        )

    settings = Settings(_env_file=None, github_token="ghp_test", gemini_api_key="gem_test")
    router = FreeTierLLMRouter.from_settings(settings, transport=httpx.MockTransport(llm_handler))
    exec_res = handle_pr_command(
        cmd=parsed_cmd,
        settings=settings,
        github_transport=httpx.MockTransport(gh_handler),
        llm_router=router,
    )
    assert exec_res.handled is True
    assert exec_res.reply_posted is True
    assert "String interpolation" in posted_replies[0]


def test_feedback_collector_syncs_reactions_and_accepted_suggestions() -> None:
    trace_uuid = "11111111-2222-3333-4444-555555555555"
    summary_body = (
        f"<!-- codeguard-ai-summary -->\n<!-- codeguard-trace-id:{trace_uuid} -->\nSummary"
    )
    assert extract_trace_id_from_comment(summary_body) == trace_uuid

    def gh_handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith("/issues/7/comments"):
            return httpx.Response(200, json=[{"id": 10, "body": summary_body}])
        if path.endswith("/pulls/7/comments"):
            return httpx.Response(
                200,
                json=[{"id": 20, "body": "```suggestion\nfix()\n```\nConfidence: 0.91"}],
            )
        if path.endswith("/pulls/7/commits"):
            return httpx.Response(
                200,
                json=[{"commit": {"message": "Apply suggestions from code review"}}],
            )
        if path.endswith("/issues/comments/10/reactions"):
            return httpx.Response(200, json=[{"content": "+1"}])
        if path.endswith("/pulls/comments/20/reactions"):
            return httpx.Response(200, json=[{"content": "-1"}])
        return httpx.Response(404)

    langfuse_batches: list[dict[str, object]] = []

    def lf_handler(request: httpx.Request) -> httpx.Response:
        langfuse_batches.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(207, json={})

    settings = Settings(
        _env_file=None,
        github_token="ghp_test",
        langfuse_enabled=True,
        langfuse_public_key="pk-lf-1",
        langfuse_secret_key="sk-lf-1",
    )
    report = collect_pr_feedback(
        settings=settings,
        repo="acme/demo",
        pr_number=7,
        github_transport=httpx.MockTransport(gh_handler),
        langfuse_transport=httpx.MockTransport(lf_handler),
    )

    assert report.trace_ids_found == [trace_uuid]
    signals = {item.signal for item in report.items}
    assert signals == {"thumbs_up", "thumbs_down", "suggestion_accepted"}
    assert report.scores_sent == 3
    assert len(langfuse_batches) == 3
