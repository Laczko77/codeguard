"""Async Redis/in-memory job queue and >=20-concurrency PR worker pool (CG-213)."""

from __future__ import annotations

import asyncio
import logging
import uuid
from collections import deque
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from typing import Any, Literal, Protocol

from pydantic import BaseModel, Field

from codeguard.config import Settings
from codeguard.github.client import PRMetadata
from codeguard.github.commands import ParsedPRCommand, handle_pr_command
from codeguard.runner import ReviewRunResult, run_pr_review
from codeguard.server.quota import RepoQuotaGuard

logger = logging.getLogger(__name__)

JobType = Literal["pr_review", "pr_command"]


class PRReviewJob(BaseModel):
    """Serializable background job enqueued by the FastAPI webhook receiver."""

    job_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    job_type: JobType = "pr_review"
    repo: str
    pr_number: int
    installation_id: int | None = None
    metadata: PRMetadata | None = None
    command: ParsedPRCommand | None = None
    enqueued_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())


class QueueBackend(Protocol):
    """Async FIFO queue abstraction supporting Redis and in-memory backends."""

    async def enqueue(self, job: PRReviewJob) -> int:
        """Push a job onto the queue and return new queue depth."""
        ...

    async def dequeue(self, timeout_seconds: float = 1.0) -> PRReviewJob | None:
        """Pop the next job or return None if queue is empty."""
        ...

    async def size(self) -> int:
        """Return current queue length."""
        ...


class InMemoryAsyncQueue:
    """In-memory async FIFO queue for fast unit tests and single-process execution."""

    def __init__(self) -> None:
        self._items: deque[str] = deque()

    async def enqueue(self, job: PRReviewJob) -> int:
        """Serialize and push job."""
        self._items.append(job.model_dump_json())
        return len(self._items)

    async def dequeue(self, timeout_seconds: float = 0.0) -> PRReviewJob | None:  # noqa: ARG002
        """Pop oldest job if present."""
        if not self._items:
            return None
        raw = self._items.popleft()
        return PRReviewJob.model_validate_json(raw)

    async def size(self) -> int:
        """Return queue depth."""
        return len(self._items)


class RedisAsyncQueue:
    """Redis list-backed async job queue (`RPUSH` / `BLPOP` / `LPOP`)."""

    def __init__(self, redis_url: str, *, queue_key: str = "codeguard:pr_jobs") -> None:
        import redis.asyncio as aioredis

        self._client: Any = aioredis.from_url(redis_url, decode_responses=True)
        self._key = queue_key

    async def enqueue(self, job: PRReviewJob) -> int:
        """Push job JSON to Redis list."""
        length = await self._client.rpush(self._key, job.model_dump_json())
        return int(length)

    async def dequeue(self, timeout_seconds: float = 1.0) -> PRReviewJob | None:
        """Pop job from Redis list (non-blocking if timeout_seconds <= 0)."""
        if timeout_seconds <= 0:
            raw = await self._client.lpop(self._key)
            return PRReviewJob.model_validate_json(raw) if raw else None

        res = await self._client.blpop(self._key, timeout=max(1, int(timeout_seconds)))
        if not res:
            return None
        _, raw = res
        return PRReviewJob.model_validate_json(raw)

    async def size(self) -> int:
        """Return current Redis list length."""
        return int(await self._client.llen(self._key))


JobHandler = Callable[[PRReviewJob], Awaitable[ReviewRunResult | None]]


class PRWorkerPool:
    """Concurrent asyncio worker pool processing >= 20 PR jobs simultaneously."""

    def __init__(
        self,
        *,
        queue: QueueBackend,
        settings: Settings,
        quota_guard: RepoQuotaGuard | None = None,
        concurrency: int | None = None,
        job_handler: JobHandler | None = None,
    ) -> None:
        self.queue = queue
        self.settings = settings
        self.quota_guard = quota_guard or RepoQuotaGuard.from_settings(settings)
        self.concurrency = concurrency or settings.worker_concurrency
        self._semaphore = asyncio.Semaphore(self.concurrency)
        self._custom_handler = job_handler
        self.processed_count = 0
        self.skipped_quota_count = 0

    async def _default_execute(self, job: PRReviewJob) -> ReviewRunResult | None:
        quota = self.quota_guard.check_allowed(job.repo)
        if not quota.allowed:
            logger.warning("Quota exceeded for %s: %s", job.repo, quota.reason)
            self.skipped_quota_count += 1
            return None

        if job.job_type == "pr_command" and job.command is not None:
            await asyncio.to_thread(
                handle_pr_command,
                cmd=job.command,
                settings=self.settings,
            )
            self.quota_guard.record_usage(job.repo, tokens_used=0, requests_used=1)
            return None

        result = await asyncio.to_thread(
            run_pr_review,
            settings=self.settings,
            repo=job.repo,
            pr_number=job.pr_number,
        )
        tokens = result.review_result.total_tokens if result.review_result else 0
        self.quota_guard.record_usage(job.repo, tokens_used=tokens, requests_used=1)
        return result

    async def _process_one(self, job: PRReviewJob) -> None:
        async with self._semaphore:
            try:
                if self._custom_handler is not None:
                    await self._custom_handler(job)
                else:
                    await self._default_execute(job)
                self.processed_count += 1
            except Exception as exc:
                # Fail-open inside worker: log and continue processing remaining jobs.
                logger.warning("Worker job %s failed (fail-open): %s", job.job_id, exc)

    async def drain_until_empty(self) -> int:
        """Process all currently queued jobs concurrently up to `self.concurrency`."""
        tasks: list[asyncio.Task[None]] = []
        while True:
            job = await self.queue.dequeue(timeout_seconds=0.0)
            if job is None:
                break
            tasks.append(asyncio.create_task(self._process_one(job)))

        if tasks:
            await asyncio.gather(*tasks)
        return len(tasks)

    async def run_forever(self, stop_event: asyncio.Event | None = None) -> None:
        """Continuously poll queue and dispatch up to `self.concurrency` jobs."""
        active_tasks: set[asyncio.Task[None]] = set()
        while stop_event is None or not stop_event.is_set():
            if len(active_tasks) >= self.concurrency:
                done, active_tasks = await asyncio.wait(
                    active_tasks, return_when=asyncio.FIRST_COMPLETED
                )
                for t in done:
                    t.result()
                continue

            job = await self.queue.dequeue(timeout_seconds=1.0)
            if job is None:
                continue
            task = asyncio.create_task(self._process_one(job))
            active_tasks.add(task)
            task.add_done_callback(active_tasks.discard)

        if active_tasks:
            await asyncio.gather(*active_tasks)
