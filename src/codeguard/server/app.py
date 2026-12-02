"""FastAPI GitHub Webhook server with HMAC-SHA256 verification and 202 Accepted (CG-212)."""

from __future__ import annotations

import hashlib
import hmac
from typing import Any

from fastapi import FastAPI, Header, HTTPException, Request, status

from codeguard import __version__
from codeguard.config import Settings, get_settings
from codeguard.github.client import SUPPORTED_PR_ACTIONS, PRMetadata
from codeguard.github.commands import ParsedPRCommand, parse_pr_command
from codeguard.server.queue import (
    InMemoryAsyncQueue,
    PRReviewJob,
    QueueBackend,
    RedisAsyncQueue,
)
from codeguard.server.quota import RepoQuotaGuard


def verify_github_signature(
    payload_body: bytes,
    signature_header: str | None,
    secret: str,
) -> bool:
    """Validate GitHub `X-Hub-Signature-256` HMAC digest in constant time."""
    if not signature_header or not signature_header.startswith("sha256="):
        return False
    expected_mac = hmac.new(
        secret.encode("utf-8"),
        msg=payload_body,
        digestmod=hashlib.sha256,
    ).hexdigest()
    expected = f"sha256={expected_mac}"
    return hmac.compare_digest(expected, signature_header)


def create_app(
    *,
    settings: Settings | None = None,
    queue: QueueBackend | None = None,
    quota_guard: RepoQuotaGuard | None = None,
    use_redis: bool = False,
) -> FastAPI:
    """Construct and configure the FastAPI webhook application."""
    cfg = settings or get_settings()
    active_queue: QueueBackend = queue or (
        RedisAsyncQueue(cfg.redis_url) if use_redis else InMemoryAsyncQueue()
    )
    active_quota = quota_guard or RepoQuotaGuard.from_settings(cfg, use_redis=use_redis)

    app = FastAPI(title="CodeGuard AI Webhook Server", version=__version__)
    app.state.settings = cfg
    app.state.queue = active_queue
    app.state.quota_guard = active_quota

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "version": __version__,
            "worker_concurrency": cfg.worker_concurrency,
            "queue_size": await active_queue.size(),
        }

    @app.post("/webhooks/github", status_code=status.HTTP_202_ACCEPTED)
    async def github_webhook(
        request: Request,
        x_github_event: str = Header(default=""),
        x_hub_signature_256: str | None = Header(default=None),
    ) -> dict[str, Any]:
        body = await request.body()

        secret = (
            cfg.github_webhook_secret.get_secret_value()
            if cfg.github_webhook_secret
            else None
        )
        if secret and not verify_github_signature(body, x_hub_signature_256, secret):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid X-Hub-Signature-256 webhook signature.",
            )

        payload: dict[str, Any] = await request.json()
        if x_github_event == "ping":
            return {"status": "pong"}

        repo_data = payload.get("repository") or {}
        repo_name = str(repo_data.get("full_name") or "")
        installation_id_raw = (payload.get("installation") or {}).get("id")
        installation_id = int(installation_id_raw) if isinstance(installation_id_raw, int) else None

        if x_github_event == "pull_request":
            action = str(payload.get("action") or "")
            if action not in SUPPORTED_PR_ACTIONS:
                return {"status": "ignored", "reason": f"unsupported action '{action}'"}

            pr = payload.get("pull_request") or {}
            pr_number = int(pr.get("number") or 0)
            if not repo_name or pr_number <= 0:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Missing repository or pull_request.number.",
                )

            quota = active_quota.check_allowed(repo_name)
            if not quota.allowed:
                return {"status": "quota_exceeded", "reason": quota.reason}

            base = pr.get("base") or {}
            head = pr.get("head") or {}
            user = pr.get("user") or {}
            metadata = PRMetadata(
                repo=repo_name,
                pr_number=pr_number,
                title=str(pr.get("title") or ""),
                body=str(pr.get("body") or ""),
                author=str(user.get("login") or ""),
                base_ref=str(base.get("ref") or ""),
                head_ref=str(head.get("ref") or ""),
                base_sha=str(base.get("sha") or ""),
                head_sha=str(head.get("sha") or ""),
                action=action,
            )
            job = PRReviewJob(
                job_type="pr_review",
                repo=repo_name,
                pr_number=pr_number,
                installation_id=installation_id,
                metadata=metadata,
            )
            depth = await active_queue.enqueue(job)
            return {
                "status": "queued",
                "job_id": job.job_id,
                "job_type": job.job_type,
                "queue_size": depth,
            }

        if x_github_event in {"issue_comment", "pull_request_review_comment"}:
            comment = payload.get("comment") or {}
            comment_body = str(comment.get("body") or "")
            parsed_cmd = parse_pr_command(comment_body)
            if parsed_cmd is None:
                return {"status": "ignored", "reason": "no /codeguard command"}

            pr_num = 0
            if isinstance(payload.get("pull_request"), dict):
                pr_num = int(payload["pull_request"].get("number") or 0)
            elif isinstance(payload.get("issue"), dict) and "pull_request" in payload["issue"]:
                pr_num = int(payload["issue"].get("number") or 0)

            if not repo_name or pr_num <= 0:
                return {"status": "ignored", "reason": "not a pull request comment"}

            quota = active_quota.check_allowed(repo_name)
            if not quota.allowed:
                return {"status": "quota_exceeded", "reason": quota.reason}

            cmd_name, cmd_arg = parsed_cmd
            user = comment.get("user") or {}
            cmd_obj = ParsedPRCommand(
                command=cmd_name,
                argument=cmd_arg,
                repo=repo_name,
                pr_number=pr_num,
                comment_id=int(comment.get("id") or 0),
                comment_author=str(user.get("login") or ""),
                comment_body=comment_body,
                comment_path=str(comment["path"]) if comment.get("path") else None,
                comment_line=(
                    int(comment["line"]) if isinstance(comment.get("line"), int) else None
                ),
            )
            job = PRReviewJob(
                job_type="pr_command",
                repo=repo_name,
                pr_number=pr_num,
                installation_id=installation_id,
                command=cmd_obj,
            )
            depth = await active_queue.enqueue(job)
            return {
                "status": "queued",
                "job_id": job.job_id,
                "job_type": job.job_type,
                "queue_size": depth,
            }

        return {"status": "ignored", "reason": f"unhandled event '{x_github_event}'"}

    @app.post("/webhooks/gitlab", status_code=status.HTTP_202_ACCEPTED)
    async def gitlab_webhook(
        request: Request,
        x_gitlab_event: str = Header(default=""),
        x_gitlab_token: str | None = Header(default=None),
    ) -> dict[str, Any]:
        gl_secret = (
            cfg.gitlab_webhook_token.get_secret_value()
            if cfg.gitlab_webhook_token
            else None
        )
        if gl_secret and (
            not x_gitlab_token or not hmac.compare_digest(gl_secret, x_gitlab_token)
        ):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid X-Gitlab-Token webhook header.",
            )

        payload: dict[str, Any] = await request.json()
        project = payload.get("project") or {}
        repo_name = str(project.get("path_with_namespace") or "")
        attrs = payload.get("object_attributes") or {}

        if x_gitlab_event == "Merge Request Hook":
            action = str(attrs.get("action") or "")
            if action not in {"open", "update", "reopen"}:
                return {"status": "ignored", "reason": f"unsupported MR action '{action}'"}

            mr_iid = int(attrs.get("iid") or 0)
            if not repo_name or mr_iid <= 0:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Missing project.path_with_namespace or object_attributes.iid.",
                )

            quota = active_quota.check_allowed(repo_name)
            if not quota.allowed:
                return {"status": "quota_exceeded", "reason": quota.reason}

            user = payload.get("user") or {}
            metadata = PRMetadata(
                repo=repo_name,
                pr_number=mr_iid,
                title=str(attrs.get("title") or ""),
                body=str(attrs.get("description") or ""),
                author=str(user.get("username") or ""),
                base_ref=str(attrs.get("target_branch") or ""),
                head_ref=str(attrs.get("source_branch") or ""),
                head_sha=str(((attrs.get("last_commit") or {}).get("id")) or ""),
                action="opened" if action == "open" else "synchronize",
            )
            job = PRReviewJob(
                job_type="pr_review",
                repo=repo_name,
                pr_number=mr_iid,
                metadata=metadata,
            )
            depth = await active_queue.enqueue(job)
            return {
                "status": "queued",
                "platform": "gitlab",
                "job_id": job.job_id,
                "queue_size": depth,
            }

        if x_gitlab_event == "Note Hook" and attrs.get("noteable_type") == "MergeRequest":
            note_body = str(attrs.get("note") or "")
            parsed_cmd = parse_pr_command(note_body)
            mr = payload.get("merge_request") or {}
            mr_iid = int(mr.get("iid") or 0)
            if parsed_cmd is None or not repo_name or mr_iid <= 0:
                return {"status": "ignored", "reason": "no /codeguard MR command"}

            cmd_name, cmd_arg = parsed_cmd
            user = payload.get("user") or {}
            job = PRReviewJob(
                job_type="pr_command",
                repo=repo_name,
                pr_number=mr_iid,
                command=ParsedPRCommand(
                    command=cmd_name,
                    argument=cmd_arg,
                    repo=repo_name,
                    pr_number=mr_iid,
                    comment_id=int(attrs.get("id") or 0),
                    comment_author=str(user.get("username") or ""),
                    comment_body=note_body,
                ),
            )
            depth = await active_queue.enqueue(job)
            return {
                "status": "queued",
                "platform": "gitlab",
                "job_id": job.job_id,
                "queue_size": depth,
            }

        return {"status": "ignored", "reason": f"unhandled GitLab event '{x_gitlab_event}'"}

    return app
