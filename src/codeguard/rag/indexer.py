"""Incremental repository indexer syncing AST code and documentation chunks to Qdrant."""

from __future__ import annotations

import subprocess
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel

from codeguard.github.filter import DEFAULT_EXCLUDED_PATTERNS, is_excluded_path
from codeguard.rag.ast_chunker import chunk_code_file, detect_code_language
from codeguard.rag.doc_chunker import chunk_doc_file, is_doc_file
from codeguard.rag.store import QdrantRAGStore
from codeguard.safety.secrets import redact_secrets_and_pii


class IndexStats(BaseModel):
    """Summary counters produced by an indexing run."""

    indexed_files: int = 0
    deleted_files: int = 0
    skipped_files: int = 0
    code_chunks_upserted: int = 0
    doc_chunks_upserted: int = 0


def get_git_changed_files(
    repo_root: Path | str,
    base_ref: str,
    head_ref: str = "HEAD",
) -> tuple[list[str], list[str]]:
    """Return `(modified_or_added_paths, deleted_paths)` between two git refs."""
    proc = subprocess.run(
        ["git", "-C", str(repo_root), "diff", "--name-status", base_ref, head_ref],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
        timeout=30,
    )
    changed: list[str] = []
    deleted: list[str] = []
    for raw_line in proc.stdout.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split("\t")
        status = parts[0]
        if status.startswith("D") and len(parts) >= 2:
            deleted.append(parts[1])
        elif status.startswith("R") and len(parts) >= 3:
            deleted.append(parts[1])
            changed.append(parts[2])
        elif len(parts) >= 2:
            changed.append(parts[1])
    return changed, deleted


class RepositoryIndexer:
    """Indexes source files and documentation incrementally into dual Qdrant collections."""

    def __init__(
        self,
        store: QdrantRAGStore,
        *,
        exclude_patterns: Sequence[str] = DEFAULT_EXCLUDED_PATTERNS,
        use_gitleaks: bool = False,
    ) -> None:
        self._store = store
        self._exclude_patterns = tuple(exclude_patterns)
        self._use_gitleaks = use_gitleaks

    def _is_git_ignored_dir(self, rel_path: str) -> bool:
        parts = Path(rel_path).parts
        return any(part == ".git" for part in parts)

    def index_paths(
        self,
        repo_root: Path | str,
        paths: Sequence[str],
        *,
        deleted_paths: Sequence[str] = (),
    ) -> IndexStats:
        """Incrementally update modified/added files and remove deleted files from Qdrant."""
        root = Path(repo_root)
        stats = IndexStats()
        self._store.ensure_collections()

        for rel in deleted_paths:
            normalized = rel.replace("\\", "/")
            self._store.delete_by_file_path(self._store.code_collection, normalized)
            self._store.delete_by_file_path(self._store.docs_collection, normalized)
            stats.deleted_files += 1

        for rel in paths:
            normalized = rel.replace("\\", "/")
            if self._is_git_ignored_dir(normalized) or is_excluded_path(
                normalized, self._exclude_patterns
            ):
                stats.skipped_files += 1
                continue

            full_path = root / normalized
            if not full_path.is_file():
                # File disappeared from working tree; treat as deleted.
                self._store.delete_by_file_path(self._store.code_collection, normalized)
                self._store.delete_by_file_path(self._store.docs_collection, normalized)
                stats.deleted_files += 1
                continue

            try:
                raw_text = full_path.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                stats.skipped_files += 1
                continue

            # Always mask secrets/PII before embedding or storing chunks in vector DB.
            redacted = redact_secrets_and_pii(raw_text, use_gitleaks=self._use_gitleaks)
            clean_text = redacted.sanitized_text

            if detect_code_language(normalized) is not None:
                self._store.delete_by_file_path(self._store.code_collection, normalized)
                chunks = chunk_code_file(normalized, clean_text)
                stats.code_chunks_upserted += self._store.upsert_chunks(
                    self._store.code_collection, chunks
                )
                stats.indexed_files += 1
            elif is_doc_file(normalized):
                self._store.delete_by_file_path(self._store.docs_collection, normalized)
                chunks = chunk_doc_file(normalized, clean_text)
                stats.doc_chunks_upserted += self._store.upsert_chunks(
                    self._store.docs_collection, chunks
                )
                stats.indexed_files += 1
            else:
                stats.skipped_files += 1

        return stats

    def index_repository(self, repo_root: Path | str) -> IndexStats:
        """Walk all eligible source and documentation files in a repository and index them."""
        root = Path(repo_root)
        rel_paths: list[str] = []
        for path in sorted(root.rglob("*")):
            if not path.is_file():
                continue
            rel = path.relative_to(root).as_posix()
            rel_paths.append(rel)
        return self.index_paths(root, rel_paths)
