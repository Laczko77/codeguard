"""GitHub App JWT generation and installation access token exchange (CG-211)."""

from __future__ import annotations

import time
from typing import Any

import httpx
import jwt

from codeguard.github.client import GitHubClientError


def build_app_jwt(
    *,
    app_id: str,
    private_key_pem: str,
    now_ts: int | None = None,
) -> str:
    """Create a short-lived RS256 JWT (max 10 min) to authenticate as a GitHub App."""
    issued_at = (now_ts if now_ts is not None else int(time.time())) - 60
    payload: dict[str, Any] = {
        "iat": issued_at,
        "exp": issued_at + 540,
        "iss": app_id,
    }
    return str(jwt.encode(payload, private_key_pem, algorithm="RS256"))


class GitHubAppAuthClient:
    """Exchanges a GitHub App JWT for scoped installation access tokens."""

    def __init__(
        self,
        *,
        app_id: str,
        private_key_pem: str,
        api_url: str = "https://api.github.com",
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._app_id = app_id
        self._private_key_pem = private_key_pem
        self._api_url = api_url.rstrip("/")
        self._transport = transport

    def get_installation_token(self, installation_id: int) -> str:
        """Request a short-lived installation token from GitHub."""
        app_jwt = build_app_jwt(app_id=self._app_id, private_key_pem=self._private_key_pem)
        url = f"{self._api_url}/app/installations/{installation_id}/access_tokens"
        headers = {
            "Authorization": f"Bearer {app_jwt}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        }
        try:
            with httpx.Client(timeout=15.0, transport=self._transport) as client:
                resp = client.post(url, headers=headers)
                resp.raise_for_status()
                data = resp.json()
        except httpx.HTTPError as exc:
            raise GitHubClientError(
                f"Failed to obtain installation token for {installation_id}: {exc}"
            ) from exc

        token = data.get("token")
        if not isinstance(token, str) or not token:
            raise GitHubClientError("GitHub installation token response missing 'token'.")
        return token
