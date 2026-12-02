"""GitHub REST API client and GitHub Actions PR event loader."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import httpx
from pydantic import BaseModel

from codeguard.github.diff import ParsedDiff, parse_unified_diff

SUPPORTED_PR_ACTIONS: frozenset[str] = frozenset({"opened", "synchronize", "reopened"})


class GitHubClientError(RuntimeError):
    """Raised when a GitHub API request or event payload fails."""


class PRMetadata(BaseModel):
    """Normalized metadata for a GitHub Pull Request."""

    repo: str
    pr_number: int
    title: str = ""
    body: str = ""
    author: str = ""
    base_ref: str = ""
    head_ref: str = ""
    base_sha: str = ""
    head_sha: str = ""
    action: str = "opened"


class PRContext(BaseModel):
    """Combined PR metadata, raw unified diff, and parsed diff structure."""

    metadata: PRMetadata
    raw_diff: str
    parsed_diff: ParsedDiff


def load_pr_event(event_path: Path | str) -> PRMetadata:
    """Load Pull Request metadata from a GitHub Actions GITHUB_EVENT_PATH JSON file."""
    path = Path(event_path)
    if not path.is_file():
        raise GitHubClientError(f"GitHub event file not found: {path}")

    try:
        payload: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise GitHubClientError(f"Failed to parse GitHub event file '{path}': {exc}") from exc

    pr = payload.get("pull_request")
    repo_data = payload.get("repository")
    if not isinstance(pr, dict) or not isinstance(repo_data, dict):
        raise GitHubClientError("GitHub event payload does not contain 'pull_request' data.")

    repo_full_name = repo_data.get("full_name")
    pr_number = pr.get("number")
    if not isinstance(repo_full_name, str) or not isinstance(pr_number, int):
        raise GitHubClientError("GitHub event payload is missing repository.full_name or number.")

    base = pr.get("base") or {}
    head = pr.get("head") or {}
    user = pr.get("user") or {}

    return PRMetadata(
        repo=repo_full_name,
        pr_number=pr_number,
        title=str(pr.get("title") or ""),
        body=str(pr.get("body") or ""),
        author=str(user.get("login") or ""),
        base_ref=str(base.get("ref") or ""),
        head_ref=str(head.get("ref") or ""),
        base_sha=str(base.get("sha") or ""),
        head_sha=str(head.get("sha") or ""),
        action=str(payload.get("action") or "opened"),
    )


def load_local_git_diff(
    base_ref: str,
    head_ref: str = "HEAD",
    *,
    repo_path: Path | str = ".",
) -> str:
    """Read unified diff between two git refs using the local git CLI."""
    try:
        result = subprocess.run(
            ["git", "-C", str(repo_path), "diff", "--unified=3", f"{base_ref}...{head_ref}"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise GitHubClientError(f"Local git diff failed: {exc}") from exc
    return result.stdout


class GitHubClient:
    """Synchronous GitHub REST API v3 client for fetching PR details and diffs."""

    def __init__(
        self,
        *,
        token: str | None = None,
        api_url: str = "https://api.github.com",
        timeout_seconds: float = 20.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._api_url = api_url.rstrip("/")
        headers: dict[str, str] = {
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "codeguard-ai/0.1.0",
        }
        if token:
            headers["Authorization"] = f"Bearer {token}"

        self._client = httpx.Client(
            base_url=self._api_url,
            headers=headers,
            timeout=timeout_seconds,
            transport=transport,
        )

    def __enter__(self) -> GitHubClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        """Close the underlying HTTP client."""
        self._client.close()

    def get_pr_metadata(self, repo: str, pr_number: int) -> PRMetadata:
        """Fetch PR metadata from the GitHub REST API."""
        url = f"/repos/{repo}/pulls/{pr_number}"
        try:
            response = self._client.get(url, headers={"Accept": "application/vnd.github+json"})
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise GitHubClientError(
                f"Failed to fetch PR metadata for {repo}#{pr_number}: {exc}"
            ) from exc

        data = response.json()
        base = data.get("base") or {}
        head = data.get("head") or {}
        user = data.get("user") or {}

        return PRMetadata(
            repo=repo,
            pr_number=pr_number,
            title=str(data.get("title") or ""),
            body=str(data.get("body") or ""),
            author=str(user.get("login") or ""),
            base_ref=str(base.get("ref") or ""),
            head_ref=str(head.get("ref") or ""),
            base_sha=str(base.get("sha") or ""),
            head_sha=str(head.get("sha") or ""),
            action="opened",
        )

    def get_pr_diff(self, repo: str, pr_number: int) -> str:
        """Fetch raw unified diff for a Pull Request via the GitHub REST API."""
        url = f"/repos/{repo}/pulls/{pr_number}"
        try:
            response = self._client.get(url, headers={"Accept": "application/vnd.github.v3.diff"})
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise GitHubClientError(
                f"Failed to fetch PR diff for {repo}#{pr_number}: {exc}"
            ) from exc
        return response.text

    def fetch_pr_context(
        self,
        repo: str,
        pr_number: int,
        *,
        event_metadata: PRMetadata | None = None,
    ) -> PRContext:
        """Fetch PR metadata (if not supplied) and parsed unified diff."""
        metadata = event_metadata or self.get_pr_metadata(repo, pr_number)
        raw_diff = self.get_pr_diff(repo, pr_number)
        return PRContext(
            metadata=metadata,
            raw_diff=raw_diff,
            parsed_diff=parse_unified_diff(raw_diff),
        )
