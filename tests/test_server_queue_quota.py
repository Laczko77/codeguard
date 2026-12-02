"""Unit and concurrency tests for Epic 2.5: GitHub App, FastAPI Webhook, Queue, and Quota."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
from pathlib import Path

import httpx
import jwt
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi.testclient import TestClient

from codeguard.config import Settings
from codeguard.github.app_auth import GitHubAppAuthClient, build_app_jwt
from codeguard.server.app import create_app, verify_github_signature
from codeguard.server.queue import InMemoryAsyncQueue, PRReviewJob, PRWorkerPool
from codeguard.server.quota import RepoQuotaGuard


def test_github_app_manifest_and_jwt_exchange() -> None:
    manifest_path = Path(__file__).resolve().parents[1] / "github-app-manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    perms = manifest["default_permissions"]
    assert perms["contents"] == "read"
    assert perms["pull_requests"] == "write"
    assert "administration" not in perms

    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    pem = private_key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    ).decode("utf-8")

    token = build_app_jwt(app_id="12345", private_key_pem=pem)
    decoded = jwt.decode(
        token,
        private_key.public_key(),
        algorithms=["RS256"],
        options={"verify_iat": False},
    )
    assert decoded["iss"] == "12345"

    def gh_handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(201, json={"token": "ghs_installation_token_xyz"})

    auth_client = GitHubAppAuthClient(
        app_id="12345",
        private_key_pem=pem,
        transport=httpx.MockTransport(gh_handler),
    )
    assert auth_client.get_installation_token(99) == "ghs_installation_token_xyz"


def test_repo_quota_guard_limits() -> None:
    guard = RepoQuotaGuard(
        daily_token_limit=1000,
        monthly_token_limit=2500,
        daily_request_limit=3,
    )
    assert guard.check_allowed("acme/demo").allowed is True

    guard.record_usage("acme/demo", tokens_used=600)
    guard.record_usage("acme/demo", tokens_used=500)
    status_tok = guard.check_allowed("acme/demo")
    assert status_tok.allowed is False
    assert "Daily token limit" in (status_tok.reason or "")

    # Separate repo hitting daily request limit
    for _ in range(3):
        guard.record_usage("acme/other", tokens_used=10)
    status_req = guard.check_allowed("acme/other")
    assert status_req.allowed is False
    assert "Daily request limit" in (status_req.reason or "")


def _sign_payload(body: bytes, secret: str) -> str:
    digest = hmac.new(secret.encode("utf-8"), msg=body, digestmod=hashlib.sha256).hexdigest()
    return f"sha256={digest}"


def test_fastapi_webhook_hmac_and_202_queueing() -> None:
    secret = "super-webhook-secret"
    settings = Settings(_env_file=None, github_webhook_secret=secret)
    queue = InMemoryAsyncQueue()
    quota = RepoQuotaGuard(daily_request_limit=2)
    app = create_app(settings=settings, queue=queue, quota_guard=quota)
    client = TestClient(app)

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["worker_concurrency"] == 20

    pr_payload = json.dumps(
        {
            "action": "opened",
            "installation": {"id": 55},
            "repository": {"full_name": "acme/demo"},
            "pull_request": {
                "number": 10,
                "title": "Add endpoint",
                "body": "",
                "user": {"login": "dev"},
                "base": {"ref": "main", "sha": "aaa"},
                "head": {"ref": "feat", "sha": "bbb"},
            },
        }
    ).encode("utf-8")

    # Invalid signature -> 401
    bad_resp = client.post(
        "/webhooks/github",
        content=pr_payload,
        headers={
            "X-GitHub-Event": "pull_request",
            "X-Hub-Signature-256": "sha256=invalid",
        },
    )
    assert bad_resp.status_code == 401

    # Valid signature -> 202 Accepted and queued
    sig = _sign_payload(pr_payload, secret)
    assert verify_github_signature(pr_payload, sig, secret) is True
    ok_resp = client.post(
        "/webhooks/github",
        content=pr_payload,
        headers={
            "X-GitHub-Event": "pull_request",
            "X-Hub-Signature-256": sig,
        },
    )
    assert ok_resp.status_code == 202
    assert ok_resp.json()["status"] == "queued"
    assert ok_resp.json()["queue_size"] == 1

    # Interactive command webhook -> 202 Accepted
    cmd_payload = json.dumps(
        {
            "action": "created",
            "repository": {"full_name": "acme/demo"},
            "issue": {"number": 10, "pull_request": {"url": "..."}},
            "comment": {"id": 7, "body": "/codeguard doc-update", "user": {"login": "dev"}},
        }
    ).encode("utf-8")
    cmd_resp = client.post(
        "/webhooks/github",
        content=cmd_payload,
        headers={
            "X-GitHub-Event": "issue_comment",
            "X-Hub-Signature-256": _sign_payload(cmd_payload, secret),
        },
    )
    assert cmd_resp.status_code == 202
    assert cmd_resp.json()["job_type"] == "pr_command"
    assert cmd_resp.json()["queue_size"] == 2


@pytest.mark.asyncio
async def test_worker_pool_processes_20_plus_prs_concurrently() -> None:
    queue = InMemoryAsyncQueue()
    for idx in range(1, 25):
        await queue.enqueue(PRReviewJob(repo="acme/demo", pr_number=idx))

    active_now = 0
    peak_concurrent = 0
    lock = asyncio.Lock()

    async def fake_handler(_job: PRReviewJob) -> None:
        nonlocal active_now, peak_concurrent
        async with lock:
            active_now += 1
            peak_concurrent = max(peak_concurrent, active_now)
        await asyncio.sleep(0.05)
        async with lock:
            active_now -= 1
        return None

    settings = Settings(_env_file=None, worker_concurrency=20)
    pool = PRWorkerPool(queue=queue, settings=settings, job_handler=fake_handler)
    processed = await pool.drain_until_empty()

    assert processed == 24
    assert pool.processed_count == 24
    assert peak_concurrent == 20
