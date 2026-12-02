"""Per-repository daily/monthly token and request quota guard (CG-214)."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel

from codeguard.config import Settings


class QuotaStatus(BaseModel):
    """Current quota consumption and admission decision for a repository."""

    allowed: bool
    repo: str
    daily_tokens_used: int = 0
    monthly_tokens_used: int = 0
    daily_requests_used: int = 0
    reason: str | None = None


class InMemoryQuotaStore:
    """Thread/async-friendly in-memory counter store for tests and single-node runs."""

    def __init__(self) -> None:
        self._counters: dict[str, int] = {}

    def get(self, key: str) -> int:
        """Read current counter value."""
        return self._counters.get(key, 0)

    def incr_by(self, key: str, amount: int, ttl_seconds: int) -> int:  # noqa: ARG002
        """Increment counter atomically and return updated value."""
        new_val = self._counters.get(key, 0) + amount
        self._counters[key] = new_val
        return new_val


class RedisQuotaStore:
    """Redis-backed distributed counter store for multi-worker deployments."""

    def __init__(self, redis_url: str) -> None:
        import redis

        self._client: Any = redis.from_url(redis_url, decode_responses=True)

    def get(self, key: str) -> int:
        """Read counter from Redis."""
        raw = self._client.get(key)
        return int(raw) if raw is not None else 0

    def incr_by(self, key: str, amount: int, ttl_seconds: int) -> int:
        """Increment counter in Redis and ensure TTL is set."""
        pipe = self._client.pipeline()
        pipe.incrby(key, amount)
        pipe.expire(key, ttl_seconds, nx=True)
        results = pipe.execute()
        return int(results[0])


class RepoQuotaGuard:
    """Enforces daily request and daily/monthly token limits to protect free-tier quotas."""

    def __init__(
        self,
        *,
        daily_token_limit: int = 200_000,
        monthly_token_limit: int = 3_000_000,
        daily_request_limit: int = 100,
        store: InMemoryQuotaStore | RedisQuotaStore | None = None,
    ) -> None:
        self.daily_token_limit = daily_token_limit
        self.monthly_token_limit = monthly_token_limit
        self.daily_request_limit = daily_request_limit
        self._store: InMemoryQuotaStore | RedisQuotaStore = store or InMemoryQuotaStore()

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        *,
        use_redis: bool = False,
    ) -> RepoQuotaGuard:
        """Build a RepoQuotaGuard from Settings."""
        store: InMemoryQuotaStore | RedisQuotaStore = (
            RedisQuotaStore(settings.redis_url) if use_redis else InMemoryQuotaStore()
        )
        return cls(
            daily_token_limit=settings.repo_daily_token_limit,
            monthly_token_limit=settings.repo_monthly_token_limit,
            daily_request_limit=settings.repo_daily_request_limit,
            store=store,
        )

    def _keys(self, repo: str, now: datetime | None = None) -> tuple[str, str, str]:
        ts = now or datetime.now(UTC)
        day_str = ts.strftime("%Y-%m-%d")
        month_str = ts.strftime("%Y-%m")
        return (
            f"codeguard:quota:{repo}:req:{day_str}",
            f"codeguard:quota:{repo}:tok:{day_str}",
            f"codeguard:quota:{repo}:tok:{month_str}",
        )

    def check_allowed(self, repo: str, *, now: datetime | None = None) -> QuotaStatus:
        """Verify whether `repo` has remaining daily requests and daily/monthly tokens."""
        req_key, day_tok_key, month_tok_key = self._keys(repo, now)
        daily_reqs = self._store.get(req_key)
        daily_toks = self._store.get(day_tok_key)
        monthly_toks = self._store.get(month_tok_key)

        if daily_reqs >= self.daily_request_limit:
            return QuotaStatus(
                allowed=False,
                repo=repo,
                daily_tokens_used=daily_toks,
                monthly_tokens_used=monthly_toks,
                daily_requests_used=daily_reqs,
                reason=f"Daily request limit reached ({daily_reqs}/{self.daily_request_limit}).",
            )
        if daily_toks >= self.daily_token_limit:
            return QuotaStatus(
                allowed=False,
                repo=repo,
                daily_tokens_used=daily_toks,
                monthly_tokens_used=monthly_toks,
                daily_requests_used=daily_reqs,
                reason=f"Daily token limit reached ({daily_toks}/{self.daily_token_limit}).",
            )
        if monthly_toks >= self.monthly_token_limit:
            return QuotaStatus(
                allowed=False,
                repo=repo,
                daily_tokens_used=daily_toks,
                monthly_tokens_used=monthly_toks,
                daily_requests_used=daily_reqs,
                reason=f"Monthly token limit reached ({monthly_toks}/{self.monthly_token_limit}).",
            )

        return QuotaStatus(
            allowed=True,
            repo=repo,
            daily_tokens_used=daily_toks,
            monthly_tokens_used=monthly_toks,
            daily_requests_used=daily_reqs,
        )

    def record_usage(
        self,
        repo: str,
        *,
        tokens_used: int,
        requests_used: int = 1,
        now: datetime | None = None,
    ) -> QuotaStatus:
        """Record completed request and token consumption for `repo`."""
        req_key, day_tok_key, month_tok_key = self._keys(repo, now)
        daily_reqs = self._store.incr_by(req_key, max(0, requests_used), ttl_seconds=86400 * 2)
        daily_toks = self._store.incr_by(
            day_tok_key, max(0, tokens_used), ttl_seconds=86400 * 2
        )
        monthly_toks = self._store.incr_by(
            month_tok_key, max(0, tokens_used), ttl_seconds=86400 * 35
        )
        return QuotaStatus(
            allowed=(
                daily_reqs <= self.daily_request_limit
                and daily_toks <= self.daily_token_limit
                and monthly_toks <= self.monthly_token_limit
            ),
            repo=repo,
            daily_tokens_used=daily_toks,
            monthly_tokens_used=monthly_toks,
            daily_requests_used=daily_reqs,
        )
