"""GitLab Merge Request REST API v4 adapter (CG-307)."""

from __future__ import annotations

from typing import Any
from urllib.parse import quote

import httpx

from codeguard.agents.schemas import ReviewFinding
from codeguard.github.client import GitHubClientError, PRContext, PRMetadata
from codeguard.github.diff import parse_unified_diff


class GitLabClientError(GitHubClientError):
    """Raised when a GitLab API request fails."""


def build_unified_diff_from_gitlab_changes(changes: list[dict[str, Any]]) -> str:
    """Convert GitLab `/merge_requests/{iid}/changes` array into standard unified diff."""
    blocks: list[str] = []
    for item in changes:
        old_path = str(item.get("old_path") or "")
        new_path = str(item.get("new_path") or "")
        diff_body = str(item.get("diff") or "").strip("\n")
        if not diff_body:
            continue
        is_new = bool(item.get("new_file"))
        is_deleted = bool(item.get("deleted_file"))
        header = [f"diff --git a/{old_path} b/{new_path}"]
        if is_new:
            header.extend(["new file mode 100644", "--- /dev/null", f"+++ b/{new_path}"])
        elif is_deleted:
            header.extend(["deleted file mode 100644", f"--- a/{old_path}", "+++ /dev/null"])
        else:
            header.extend([f"--- a/{old_path}", f"+++ b/{new_path}"])
        header.append(diff_body)
        blocks.append("\n".join(header))
    return "\n".join(blocks) + ("\n" if blocks else "")


class GitLabClient:
    """Synchronous GitLab REST API v4 client for MR diffs and review comments."""

    def __init__(
        self,
        *,
        token: str | None = None,
        api_url: str = "https://gitlab.com/api/v4",
        timeout_seconds: float = 20.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._api_url = api_url.rstrip("/")
        headers: dict[str, str] = {"User-Agent": "codeguard-ai/0.1.0"}
        if token:
            headers["PRIVATE-TOKEN"] = token
        self._client = httpx.Client(
            base_url=self._api_url,
            headers=headers,
            timeout=timeout_seconds,
            transport=transport,
        )

    def __enter__(self) -> GitLabClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        """Close the HTTP client."""
        self._client.close()

    @staticmethod
    def _encode_project(project_id: int | str) -> str:
        return quote(str(project_id), safe="")

    def get_mr_context(self, project_id: int | str, mr_iid: int) -> PRContext:
        """Fetch GitLab MR metadata and unified diff via `/merge_requests/{iid}/changes`."""
        encoded = self._encode_project(project_id)
        try:
            resp = self._client.get(f"/projects/{encoded}/merge_requests/{mr_iid}/changes")
            resp.raise_for_status()
            data = resp.json()
        except httpx.HTTPError as exc:
            raise GitLabClientError(
                f"Failed to fetch GitLab MR {project_id}!{mr_iid}: {exc}"
            ) from exc

        diff_refs = data.get("diff_refs") or {}
        author = data.get("author") or {}
        metadata = PRMetadata(
            repo=str(project_id),
            pr_number=mr_iid,
            title=str(data.get("title") or ""),
            body=str(data.get("description") or ""),
            author=str(author.get("username") or ""),
            base_ref=str(data.get("target_branch") or ""),
            head_ref=str(data.get("source_branch") or ""),
            base_sha=str(diff_refs.get("base_sha") or ""),
            head_sha=str(diff_refs.get("head_sha") or ""),
            action="opened",
        )
        raw_diff = build_unified_diff_from_gitlab_changes(list(data.get("changes") or []))
        return PRContext(
            metadata=metadata,
            raw_diff=raw_diff,
            parsed_diff=parse_unified_diff(raw_diff),
        )

    def post_mr_note(self, project_id: int | str, mr_iid: int, body: str) -> int | None:
        """Post a summary note onto a GitLab Merge Request."""
        encoded = self._encode_project(project_id)
        try:
            resp = self._client.post(
                f"/projects/{encoded}/merge_requests/{mr_iid}/notes",
                json={"body": body},
            )
            resp.raise_for_status()
            data = resp.json()
        except httpx.HTTPError as exc:
            raise GitLabClientError(
                f"Failed to post GitLab MR note on {project_id}!{mr_iid}: {exc}"
            ) from exc
        note_id = data.get("id")
        return int(note_id) if isinstance(note_id, int) else None

    def post_mr_inline_discussion(
        self,
        project_id: int | str,
        mr_iid: int,
        *,
        finding: ReviewFinding,
        body: str,
        base_sha: str,
        head_sha: str,
        start_sha: str,
    ) -> str | None:
        """Post an inline diff discussion onto a GitLab Merge Request line."""
        encoded = self._encode_project(project_id)
        payload = {
            "body": body,
            "position": {
                "base_sha": base_sha,
                "start_sha": start_sha or base_sha,
                "head_sha": head_sha,
                "position_type": "text",
                "new_path": finding.file_path,
                "new_line": finding.line_number,
            },
        }
        try:
            resp = self._client.post(
                f"/projects/{encoded}/merge_requests/{mr_iid}/discussions",
                json=payload,
            )
            resp.raise_for_status()
            data = resp.json()
        except httpx.HTTPError as exc:
            raise GitLabClientError(
                f"Failed to post GitLab MR discussion on {project_id}!{mr_iid}: {exc}"
            ) from exc
        disc_id = data.get("id")
        return str(disc_id) if disc_id else None
