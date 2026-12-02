"""Repository-level `.codeguard.yaml` configuration loader with safe fallback (FR-07, CG-208)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, ValidationError

logger = logging.getLogger(__name__)

SeverityThreshold = Literal["CRITICAL", "HIGH", "MEDIUM", "NIT"]

_SEVERITY_LEVELS: dict[SeverityThreshold, int] = {
    "CRITICAL": 4,
    "HIGH": 3,
    "MEDIUM": 2,
    "NIT": 1,
}


class RepoConfig(BaseModel):
    """Per-repository configuration parsed from `.codeguard.yaml`."""

    exclude_paths: list[str] = Field(default_factory=list)
    custom_rules: list[str] = Field(default_factory=list)
    ignore_rules: list[str] = Field(default_factory=list)
    max_comments: int = Field(default=5, ge=1, le=25)
    min_severity: SeverityThreshold = "MEDIUM"
    doc_sync_enabled: bool = True

    def allows_severity(self, severity: SeverityThreshold) -> bool:
        """Return True if `severity` meets or exceeds `min_severity`."""
        return _SEVERITY_LEVELS[severity] >= _SEVERITY_LEVELS[self.min_severity]


def parse_repo_config_yaml(yaml_text: str) -> tuple[RepoConfig, str | None]:
    """Parse `.codeguard.yaml` text; on invalid syntax/schema, warn and fall back to defaults."""
    if not yaml_text.strip():
        return RepoConfig(), None

    try:
        loaded = yaml.safe_load(yaml_text)
    except yaml.YAMLError as exc:
        warning = f"Invalid .codeguard.yaml YAML syntax ({exc}); using default configuration."
        logger.warning(warning)
        return RepoConfig(), warning

    if loaded is None:
        return RepoConfig(), None

    if not isinstance(loaded, dict):
        warning = "Invalid .codeguard.yaml: root must be a YAML mapping; using defaults."
        logger.warning(warning)
        return RepoConfig(), warning

    try:
        return RepoConfig.model_validate(loaded), None
    except ValidationError as exc:
        warning = f"Invalid .codeguard.yaml schema ({exc.error_count()} errors); using defaults."
        logger.warning(warning)
        return RepoConfig(), warning


def load_repo_config(repo_root: Path | str | None = None) -> tuple[RepoConfig, str | None]:
    """Load `.codeguard.yaml` (or `.codeguard.yml`) from `repo_root` if present."""
    if repo_root is None:
        return RepoConfig(), None

    root = Path(repo_root)
    for filename in (".codeguard.yaml", ".codeguard.yml"):
        candidate = root / filename
        if candidate.is_file():
            try:
                content = candidate.read_text(encoding="utf-8")
            except OSError as exc:
                warning = f"Failed to read {filename} ({exc}); using default configuration."
                logger.warning(warning)
                return RepoConfig(), warning
            return parse_repo_config_yaml(content)

    return RepoConfig(), None
