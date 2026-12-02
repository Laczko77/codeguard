"""Data models for AST code chunks, documentation chunks, and RAG search results."""

from __future__ import annotations

import hashlib
import uuid
from typing import Literal

from pydantic import BaseModel

ChunkKind = Literal[
    "function",
    "method",
    "class",
    "interface",
    "enum",
    "module",
    "doc_section",
    "openapi_endpoint",
    "openapi_schema",
]

_CHUNK_NAMESPACE = uuid.UUID("6ba7b810-9dad-11d1-80b4-00c04fd430c8")


def compute_content_hash(content: str) -> str:
    """Return a stable SHA-256 hex digest for chunk content."""
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def build_chunk_id(
    *,
    file_path: str,
    symbol_name: str,
    start_line: int,
    end_line: int,
    content_hash: str,
) -> str:
    """Generate a deterministic UUID string suitable for Qdrant point IDs."""
    seed = f"{file_path}:{symbol_name}:{start_line}:{end_line}:{content_hash}"
    return str(uuid.uuid5(_CHUNK_NAMESPACE, seed))


class RAGChunk(BaseModel):
    """Semantic unit of source code or documentation stored in the vector index."""

    chunk_id: str
    file_path: str
    language: str
    kind: ChunkKind
    symbol_name: str
    parent_symbol: str | None = None
    start_line: int
    end_line: int
    content: str
    content_hash: str

    @classmethod
    def create(
        cls,
        *,
        file_path: str,
        language: str,
        kind: ChunkKind,
        symbol_name: str,
        start_line: int,
        end_line: int,
        content: str,
        parent_symbol: str | None = None,
    ) -> RAGChunk:
        """Construct a chunk with deterministic hash and UUID."""
        normalized_path = file_path.replace("\\", "/")
        content_hash = compute_content_hash(content)
        chunk_id = build_chunk_id(
            file_path=normalized_path,
            symbol_name=symbol_name,
            start_line=start_line,
            end_line=end_line,
            content_hash=content_hash,
        )
        return cls(
            chunk_id=chunk_id,
            file_path=normalized_path,
            language=language,
            kind=kind,
            symbol_name=symbol_name,
            parent_symbol=parent_symbol,
            start_line=start_line,
            end_line=end_line,
            content=content,
            content_hash=content_hash,
        )


class SearchResult(BaseModel):
    """Ranked vector search match returned from Qdrant."""

    chunk: RAGChunk
    score: float
