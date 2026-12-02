"""Versioned YAML + Jinja2 prompt template loader."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from jinja2 import StrictUndefined
from jinja2.sandbox import SandboxedEnvironment
from pydantic import BaseModel

_TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"
_JINJA_ENV = SandboxedEnvironment(
    undefined=StrictUndefined,
    autoescape=False,
    trim_blocks=True,
    lstrip_blocks=True,
)


class PromptTemplate(BaseModel):
    """Versioned prompt definition loaded from YAML."""

    name: str
    version: str
    description: str = ""
    system_template: str
    user_template: str


def load_prompt(name: str, version: str = "v1") -> PromptTemplate:
    """Load a versioned YAML prompt template from `prompts/templates/`."""
    path = _TEMPLATES_DIR / f"{name}_{version}.yaml"
    if not path.is_file():
        raise FileNotFoundError(f"Prompt template not found: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return PromptTemplate.model_validate(data)


def render_prompt(template: PromptTemplate, **context: Any) -> tuple[str, str]:
    """Render `(system_prompt, user_prompt)` with strict Jinja2 variable checking."""
    sys_rendered = _JINJA_ENV.from_string(template.system_template).render(**context)
    user_rendered = _JINJA_ENV.from_string(template.user_template).render(**context)
    return sys_rendered.strip(), user_rendered.strip()
