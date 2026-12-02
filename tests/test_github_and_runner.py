"""Unit tests for GitHub client, event loader, and fail-open runner (CG-101, CG-103)."""

from __future__ import annotations

import json
from pathlib import Path

import httpx

from codeguard.cli import main
from codeguard.config import Settings
from codeguard.github.client import GitHubClient, PRMetadata, load_pr_event
from codeguard.github.filter import FilteredPRDiff
from codeguard.runner import run_pr_review

SAMPLE_RAW_DIFF = """\
diff --git a/app.py b/app.py
index 1111111..2222222 100644
--- a/app.py
+++ b/app.py
@@ -1,2 +1,3 @@
 def hello():
-    return "hi"
+    return "hello"
+
"""


def _write_event_file(tmp_path: Path, action: str = "opened") -> Path:
    event_file = tmp_path / "event.json"
    event_file.write_text(
        json.dumps(
            {
                "action": action,
                "repository": {"full_name": "acme/demo"},
                "pull_request": {
                    "number": 42,
                    "title": "Fix greeting",
                    "body": "Updates greeting",
                    "user": {"login": "dev1"},
                    "base": {"ref": "main", "sha": "aaa111"},
                    "head": {"ref": "feat/greet", "sha": "bbb222"},
                },
            }
        ),
        encoding="utf-8",
    )
    return event_file


def test_load_pr_event_and_github_client(tmp_path: Path) -> None:
    event_file = _write_event_file(tmp_path, action="synchronize")
    meta = load_pr_event(event_file)
    assert meta.repo == "acme/demo"
    assert meta.pr_number == 42
    assert meta.action == "synchronize"
    assert meta.base_sha == "aaa111"

    def handler(request: httpx.Request) -> httpx.Response:
        if request.headers.get("accept") == "application/vnd.github.v3.diff":
            return httpx.Response(200, text=SAMPLE_RAW_DIFF)
        return httpx.Response(
            200,
            json={
                "title": "Fix greeting",
                "body": "Updates greeting",
                "user": {"login": "dev1"},
                "base": {"ref": "main", "sha": "aaa111"},
                "head": {"ref": "feat/greet", "sha": "bbb222"},
            },
        )

    transport = httpx.MockTransport(handler)
    with GitHubClient(token="ghp_test", transport=transport) as client:
        ctx = client.fetch_pr_context("acme/demo", 42)
        assert ctx.metadata.title == "Fix greeting"
        assert ctx.parsed_diff.total_additions == 2
        assert ctx.parsed_diff.files[0].path == "app.py"


def test_runner_skips_unsupported_action(tmp_path: Path) -> None:
    event_file = _write_event_file(tmp_path, action="labeled")
    settings = Settings(_env_file=None, fail_open=True)

    result = run_pr_review(settings=settings, event_path=event_file)
    assert result.status == "skipped"
    assert result.exit_code == 0


def test_runner_fail_open_on_llm_or_network_error(tmp_path: Path) -> None:
    event_file = _write_event_file(tmp_path, action="opened")
    diff_file = tmp_path / "pr.diff"
    diff_file.write_text(SAMPLE_RAW_DIFF, encoding="utf-8")

    def failing_hook(_meta: PRMetadata, _diff: FilteredPRDiff) -> None:
        raise TimeoutError("LLM API timed out after 45s")

    fail_open_settings = Settings(_env_file=None, fail_open=True)
    res_open = run_pr_review(
        settings=fail_open_settings,
        event_path=event_file,
        diff_file=diff_file,
        pipeline_hook=failing_hook,
    )
    assert res_open.status == "fail_open"
    assert res_open.exit_code == 0
    assert res_open.warning is not None
    assert "timed out" in res_open.warning

    strict_settings = Settings(_env_file=None, fail_open=False)
    res_strict = run_pr_review(
        settings=strict_settings,
        event_path=event_file,
        diff_file=diff_file,
        pipeline_hook=failing_hook,
    )
    assert res_strict.status == "error"
    assert res_strict.exit_code == 1


def test_runner_fail_open_on_github_502_error(tmp_path: Path) -> None:
    event_file = _write_event_file(tmp_path, action="opened")

    def error_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(502, text="Bad Gateway")

    settings = Settings(_env_file=None, fail_open=True, github_token="ghp_test")
    result = run_pr_review(
        settings=settings,
        event_path=event_file,
        transport=httpx.MockTransport(error_handler),
    )
    assert result.status == "fail_open"
    assert result.exit_code == 0


def test_cli_review_with_diff_file_and_fail_open(tmp_path: Path) -> None:
    diff_file = tmp_path / "sample.diff"
    diff_file.write_text(SAMPLE_RAW_DIFF, encoding="utf-8")

    assert main(["review", "--diff-file", str(diff_file)]) == 0
    # Missing inputs still exits 0 due to fail_open=True default
    assert main(["review"]) == 0
