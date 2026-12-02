"""GitLab Merge Request integration adapter."""

from codeguard.gitlab.client import (
    GitLabClient,
    GitLabClientError,
    build_unified_diff_from_gitlab_changes,
)

__all__ = [
    "GitLabClient",
    "GitLabClientError",
    "build_unified_diff_from_gitlab_changes",
]
