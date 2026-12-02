"""Qdrant vector store managing hybrid (dense + BM25 sparse) search and CPU reranking."""

from __future__ import annotations

from typing import Any, Literal

from qdrant_client import QdrantClient
from qdrant_client.http import models as qm

from codeguard.config import Settings
from codeguard.rag.embeddings import (
    CodeBM25SparseEmbedder,
    EmbeddingProvider,
    FastEmbedProvider,
    SparseEmbeddingProvider,
)
from codeguard.rag.models import RAGChunk, SearchResult
from codeguard.rag.reranker import FastEmbedCrossEncoderReranker, RerankerProvider

RetrievalMode = Literal["hybrid", "dense"]


class QdrantRAGStore:
    """Wrapper around QdrantClient supporting dual collections, hybrid RRF, and reranking."""

    def __init__(
        self,
        *,
        client: QdrantClient,
        embedder: EmbeddingProvider,
        sparse_embedder: SparseEmbeddingProvider | None = None,
        reranker: RerankerProvider | None = None,
        code_collection: str = "code_chunks",
        docs_collection: str = "doc_chunks",
        create_payload_indexes: bool = True,
    ) -> None:
        self._client = client
        self._embedder = embedder
        self._sparse_embedder: SparseEmbeddingProvider = (
            sparse_embedder or CodeBM25SparseEmbedder()
        )
        self._reranker = reranker
        self.code_collection = code_collection
        self.docs_collection = docs_collection
        self._create_payload_indexes = create_payload_indexes

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        *,
        embedder: EmbeddingProvider | None = None,
        sparse_embedder: SparseEmbeddingProvider | None = None,
        reranker: RerankerProvider | None = None,
        in_memory: bool = False,
    ) -> QdrantRAGStore:
        """Create a QdrantRAGStore from application Settings."""
        is_local = in_memory or bool(settings.qdrant_local_path)
        if in_memory:
            client = QdrantClient(":memory:")
        elif settings.qdrant_local_path:
            client = QdrantClient(path=settings.qdrant_local_path)
        else:
            api_key = (
                settings.qdrant_api_key.get_secret_value()
                if settings.qdrant_api_key
                else None
            )
            client = QdrantClient(url=settings.qdrant_url, api_key=api_key)

        chosen_embedder = embedder or FastEmbedProvider(model_name=settings.embedding_model)
        chosen_reranker: RerankerProvider | None = reranker
        if chosen_reranker is None and settings.reranker_enabled and not in_memory:
            chosen_reranker = FastEmbedCrossEncoderReranker(model_name=settings.reranker_model)

        return cls(
            client=client,
            embedder=chosen_embedder,
            sparse_embedder=sparse_embedder or CodeBM25SparseEmbedder(),
            reranker=chosen_reranker,
            code_collection=settings.qdrant_code_collection,
            docs_collection=settings.qdrant_docs_collection,
            create_payload_indexes=not is_local,
        )

    def ensure_collections(self) -> None:
        """Create `code_chunks` and `doc_chunks` with named dense + sparse vector configs."""
        dim = self._embedder.dimension
        for collection in (self.code_collection, self.docs_collection):
            if not self._client.collection_exists(collection):
                self._client.create_collection(
                    collection_name=collection,
                    vectors_config={
                        "dense": qm.VectorParams(
                            size=dim,
                            distance=qm.Distance.COSINE,
                        )
                    },
                    sparse_vectors_config={
                        "sparse": qm.SparseVectorParams(),
                    },
                )
                if self._create_payload_indexes:
                    self._client.create_payload_index(
                        collection_name=collection,
                        field_name="file_path",
                        field_schema=qm.PayloadSchemaType.KEYWORD,
                    )

    def _chunk_embedding_text(self, chunk: RAGChunk) -> str:
        header_parts = [chunk.file_path, chunk.kind, chunk.symbol_name]
        if chunk.parent_symbol:
            header_parts.append(chunk.parent_symbol)
        return " | ".join(header_parts) + "\n" + chunk.content

    def upsert_chunks(self, collection: str, chunks: list[RAGChunk]) -> int:
        """Embed (dense + sparse) and upsert semantic chunks into Qdrant."""
        if not chunks:
            return 0
        self.ensure_collections()
        texts = [self._chunk_embedding_text(c) for c in chunks]
        dense_vectors = self._embedder.embed_documents(texts)
        sparse_vectors = self._sparse_embedder.embed_sparse_documents(texts)

        points = [
            qm.PointStruct(
                id=chunk.chunk_id,
                vector={
                    "dense": dense_vec,
                    "sparse": qm.SparseVector(
                        indices=sparse_vec.indices,
                        values=sparse_vec.values,
                    ),
                },
                payload=chunk.model_dump(),
            )
            for chunk, dense_vec, sparse_vec in zip(
                chunks, dense_vectors, sparse_vectors, strict=True
            )
        ]
        self._client.upsert(collection_name=collection, points=points)
        return len(points)

    def delete_by_file_path(self, collection: str, file_path: str) -> None:
        """Delete all existing chunks belonging to `file_path` in a collection."""
        if not self._client.collection_exists(collection):
            return
        normalized = file_path.replace("\\", "/")
        self._client.delete(
            collection_name=collection,
            points_selector=qm.FilterSelector(
                filter=qm.Filter(
                    must=[
                        qm.FieldCondition(
                            key="file_path",
                            match=qm.MatchValue(value=normalized),
                        )
                    ]
                )
            ),
        )

    def search(
        self,
        collection: str,
        query: str,
        *,
        limit: int = 5,
        language: str | None = None,
        mode: RetrievalMode = "hybrid",
        prefetch_limit: int = 20,
        use_reranker: bool = True,
    ) -> list[SearchResult]:
        """Run dense baseline or hybrid (dense + sparse RRF) search with optional reranking."""
        if not query.strip() or not self._client.collection_exists(collection):
            return []

        query_filter: qm.Filter | None = None
        if language:
            query_filter = qm.Filter(
                must=[qm.FieldCondition(key="language", match=qm.MatchValue(value=language))]
            )

        fetch_k = max(limit, prefetch_limit) if (use_reranker and self._reranker) else limit
        dense_vec = self._embedder.embed_query(query)

        if mode == "dense":
            response: Any = self._client.query_points(
                collection_name=collection,
                query=dense_vec,
                using="dense",
                query_filter=query_filter,
                limit=fetch_k,
                with_payload=True,
            )
        else:
            sparse_vec = self._sparse_embedder.embed_sparse_query(query)
            response = self._client.query_points(
                collection_name=collection,
                prefetch=[
                    qm.Prefetch(
                        query=dense_vec,
                        using="dense",
                        filter=query_filter,
                        limit=fetch_k,
                    ),
                    qm.Prefetch(
                        query=qm.SparseVector(
                            indices=sparse_vec.indices,
                            values=sparse_vec.values,
                        ),
                        using="sparse",
                        filter=query_filter,
                        limit=fetch_k,
                    ),
                ],
                query=qm.FusionQuery(fusion=qm.Fusion.RRF),
                limit=fetch_k,
                with_payload=True,
            )

        results: list[SearchResult] = []
        for point in response.points:
            if point.payload:
                results.append(
                    SearchResult(
                        chunk=RAGChunk.model_validate(point.payload),
                        score=float(point.score),
                    )
                )

        if use_reranker and self._reranker is not None and results:
            return self._reranker.rerank(query, results, top_k=limit)
        return results[:limit]
