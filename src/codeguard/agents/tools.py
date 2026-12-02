"""Bounded agent tools for codebase/doc search, file lookup, and static analysis (PRD 5.2)."""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from codeguard.llm.router import ToolSpec
from codeguard.rag.store import QdrantRAGStore
from codeguard.safety.secrets import redact_secrets_and_pii


class ToolBudgetExceededError(RuntimeError):
    """Raised when an agent exceeds the maximum allowed tool/iteration budget."""


@dataclass
class ToolContext:
    """Dependencies available to agent tool calls."""

    repo_root: Path | None = None
    rag_store: QdrantRAGStore | None = None
    static_analysis_output: str | None = None
    max_file_chars: int = 12000


@dataclass
class AgentToolset:
    """Executes PRD tools with iteration limits and secret-redacted outputs."""

    context: ToolContext = field(default_factory=ToolContext)
    max_iterations: int = 8
    call_count: int = 0
    executed_tools: list[str] = field(default_factory=list)

    def tool_specs(self) -> list[ToolSpec]:
        """Return JSON schemas for all tools exposed to the review agent."""
        return [
            ToolSpec(
                name="get_file_content",
                description="Fetch file content from the repository at a specific git ref.",
                parameters={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Relative repository file path."},
                        "ref": {"type": "string", "description": "Git ref (default HEAD)."},
                    },
                    "required": ["path"],
                },
            ),
            ToolSpec(
                name="search_codebase",
                description="Semantic search across indexed repository source code chunks.",
                parameters={
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Symbol or behavior query."},
                        "limit": {"type": "integer", "description": "Max hits (default 5)."},
                    },
                    "required": ["query"],
                },
            ),
            ToolSpec(
                name="search_docs",
                description="Semantic search across indexed README, docs, ADR, and OpenAPI files.",
                parameters={
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Documentation query."},
                        "limit": {"type": "integer", "description": "Max hits (default 5)."},
                    },
                    "required": ["query"],
                },
            ),
            ToolSpec(
                name="get_static_analysis_output",
                description="Read linter/static analysis results so AI avoids duplicate warnings.",
                parameters={
                    "type": "object",
                    "properties": {},
                },
            ),
        ]

    def get_file_content(self, path: str, ref: str = "HEAD") -> str:
        """Read a repository file safely (with path-traversal protection and secret masking)."""
        if self.context.repo_root is None:
            return "Repository root is not configured."

        root = self.context.repo_root.resolve()
        cleaned_rel = path.replace("\\", "/").lstrip("/")
        target = (root / cleaned_rel).resolve()
        if not target.is_relative_to(root):
            return "Error: Access outside repository root is forbidden."

        raw_text: str | None = None
        if ref in ("", "HEAD", "WORKTREE") and target.is_file():
            try:
                raw_text = target.read_text(encoding="utf-8", errors="replace")
            except OSError as exc:
                return f"Error reading file '{cleaned_rel}': {exc}"
        elif (root / ".git").exists():
            try:
                proc = subprocess.run(
                    ["git", "-C", str(root), "show", f"{ref}:{cleaned_rel}"],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    timeout=10,
                    check=True,
                )
                raw_text = proc.stdout
            except (OSError, subprocess.SubprocessError):
                raw_text = None

        if raw_text is None:
            return f"File not found: {cleaned_rel} at ref {ref}"

        redacted = redact_secrets_and_pii(raw_text, use_gitleaks=False).sanitized_text
        if len(redacted) > self.context.max_file_chars:
            redacted = redacted[: self.context.max_file_chars] + "\n...[truncated]"
        return redacted

    def search_codebase(self, query: str, limit: int = 5) -> str:
        """Search `code_chunks` collection in Qdrant."""
        if self.context.rag_store is None:
            return "Codebase RAG index is not configured."
        hits = self.context.rag_store.search(
            self.context.rag_store.code_collection,
            query,
            limit=max(1, min(limit, 10)),
        )
        if not hits:
            return "No matching code chunks found."
        formatted: list[str] = []
        for item in hits:
            c = item.chunk
            clean = redact_secrets_and_pii(c.content, use_gitleaks=False).sanitized_text
            formatted.append(
                f"[{c.file_path}:{c.start_line}-{c.end_line}] ({c.kind} {c.symbol_name}, "
                f"score={item.score:.3f})\n{clean}"
            )
        return "\n\n".join(formatted)

    def search_docs(self, query: str, limit: int = 5) -> str:
        """Search `doc_chunks` collection in Qdrant."""
        if self.context.rag_store is None:
            return "Documentation RAG index is not configured."
        hits = self.context.rag_store.search(
            self.context.rag_store.docs_collection,
            query,
            limit=max(1, min(limit, 10)),
        )
        if not hits:
            return "No matching documentation chunks found."
        formatted: list[str] = []
        for item in hits:
            c = item.chunk
            clean = redact_secrets_and_pii(c.content, use_gitleaks=False).sanitized_text
            formatted.append(
                f"[{c.file_path}:{c.start_line}-{c.end_line}] ({c.symbol_name}, "
                f"score={item.score:.3f})\n{clean}"
            )
        return "\n\n".join(formatted)

    def get_static_analysis_output(self) -> str:
        """Return pre-supplied linter output or run ruff check if available."""
        if self.context.static_analysis_output is not None:
            return self.context.static_analysis_output.strip() or "No static analysis issues."

        if self.context.repo_root is not None and shutil.which("ruff") is not None:
            try:
                proc = subprocess.run(
                    ["ruff", "check", "--output-format", "concise", str(self.context.repo_root)],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    timeout=15,
                    check=False,
                )
                out = (proc.stdout or "").strip()
                return out or "Ruff reported 0 issues."
            except (OSError, subprocess.SubprocessError):
                pass
        return "No static analysis output available."

    def execute(self, name: str, arguments: dict[str, Any]) -> str:
        """Execute a named tool while enforcing `max_iterations`."""
        if self.call_count >= self.max_iterations:
            raise ToolBudgetExceededError(
                f"Tool budget exceeded (max_iterations={self.max_iterations})."
            )
        self.call_count += 1
        self.executed_tools.append(name)

        if name == "get_file_content":
            return self.get_file_content(
                path=str(arguments.get("path", "")),
                ref=str(arguments.get("ref", "HEAD")),
            )
        if name == "search_codebase":
            return self.search_codebase(
                query=str(arguments.get("query", "")),
                limit=int(arguments.get("limit", 5)),
            )
        if name == "search_docs":
            return self.search_docs(
                query=str(arguments.get("query", "")),
                limit=int(arguments.get("limit", 5)),
            )
        if name == "get_static_analysis_output":
            return self.get_static_analysis_output()
        return f"Unknown tool: {name}"
