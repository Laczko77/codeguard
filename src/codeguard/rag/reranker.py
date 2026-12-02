"""Free CPU-based rerankers for refining hybrid RAG retrieval results (CG-203)."""

from __future__ import annotations

from typing import Any, Protocol

from codeguard.rag.embeddings import tokenize_code_and_text
from codeguard.rag.models import SearchResult


class RerankerProvider(Protocol):
    """Protocol for second-stage retrieval rerankers."""

    def rerank(
        self,
        query: str,
        results: list[SearchResult],
        *,
        top_k: int = 5,
    ) -> list[SearchResult]:
        """Re-score and truncate candidate search results to `top_k`."""
        ...


class FastEmbedCrossEncoderReranker:
    """Zero-cost local cross-encoder reranker via FastEmbed ONNX (`BAAI/bge-reranker-base`)."""

    def __init__(self, model_name: str = "BAAI/bge-reranker-base") -> None:
        self.model_name = model_name
        self._model: Any = None

    def _get_model(self) -> Any:
        if self._model is None:
            from fastembed.rerank.cross_encoder import TextCrossEncoder

            self._model = TextCrossEncoder(model_name=self.model_name)
        return self._model

    def rerank(
        self,
        query: str,
        results: list[SearchResult],
        *,
        top_k: int = 5,
    ) -> list[SearchResult]:
        """Re-rank retrieved chunks using a local cross-encoder."""
        if not results or not query.strip():
            return results[:top_k]

        model = self._get_model()
        docs = [
            f"{r.chunk.file_path} {r.chunk.symbol_name}\n{r.chunk.content}"
            for r in results
        ]
        scores = list(model.rerank(query, docs))
        rescored = [
            SearchResult(chunk=item.chunk, score=float(score))
            for item, score in zip(results, scores, strict=True)
        ]
        rescored.sort(key=lambda r: r.score, reverse=True)
        return rescored[:top_k]


class LexicalSymbolReranker:
    """Lightweight offline CPU reranker combining symbol match and RRF prior."""

    def __init__(self, *, lexical_weight: float = 0.65) -> None:
        self._lexical_weight = lexical_weight

    def rerank(
        self,
        query: str,
        results: list[SearchResult],
        *,
        top_k: int = 5,
    ) -> list[SearchResult]:
        """Re-score candidates using exact symbol bonus, token overlap, and initial rank."""
        if not results or not query.strip():
            return results[:top_k]

        query_tokens = set(tokenize_code_and_text(query))
        query_lower = query.lower()
        max_base = max((r.score for r in results), default=1.0) or 1.0

        rescored: list[SearchResult] = []
        for item in results:
            c = item.chunk
            doc_text = f"{c.file_path} {c.symbol_name} {c.parent_symbol or ''} {c.content}"
            doc_tokens = set(tokenize_code_and_text(doc_text))

            overlap = len(query_tokens & doc_tokens) / max(1, len(query_tokens))
            exact_symbol_bonus = (
                0.5 if c.symbol_name and c.symbol_name.lower() in query_lower else 0.0
            )
            exact_path_bonus = (
                0.25 if c.file_path and c.file_path.lower() in query_lower else 0.0
            )
            lexical_score = min(1.0, overlap + exact_symbol_bonus + exact_path_bonus)
            norm_base = max(0.0, item.score / max_base)
            combined = (
                self._lexical_weight * lexical_score
                + (1.0 - self._lexical_weight) * norm_base
            )
            rescored.append(SearchResult(chunk=c, score=round(combined, 6)))

        rescored.sort(key=lambda r: r.score, reverse=True)
        return rescored[:top_k]
