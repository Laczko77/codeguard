"""RAG subsystem: Tree-sitter AST, doc chunking, hybrid Qdrant store, reranker, indexer."""

from codeguard.rag.ast_chunker import chunk_code_file, detect_code_language
from codeguard.rag.benchmark import (
    BenchmarkCase,
    ModeMetrics,
    RetrievalBenchmarkReport,
    format_benchmark_markdown,
    run_default_benchmark,
    run_retrieval_benchmark,
)
from codeguard.rag.doc_chunker import chunk_doc_file, chunk_markdown, is_doc_file
from codeguard.rag.embeddings import (
    CodeBM25SparseEmbedder,
    DeterministicHashEmbedder,
    EmbeddingProvider,
    FastEmbedProvider,
    FastEmbedSparseProvider,
    SparseEmbeddingProvider,
    SparseVectorData,
)
from codeguard.rag.indexer import IndexStats, RepositoryIndexer, get_git_changed_files
from codeguard.rag.models import ChunkKind, RAGChunk, SearchResult
from codeguard.rag.reranker import (
    FastEmbedCrossEncoderReranker,
    LexicalSymbolReranker,
    RerankerProvider,
)
from codeguard.rag.store import QdrantRAGStore, RetrievalMode

__all__ = [
    "BenchmarkCase",
    "ChunkKind",
    "CodeBM25SparseEmbedder",
    "DeterministicHashEmbedder",
    "EmbeddingProvider",
    "FastEmbedCrossEncoderReranker",
    "FastEmbedProvider",
    "FastEmbedSparseProvider",
    "IndexStats",
    "LexicalSymbolReranker",
    "ModeMetrics",
    "QdrantRAGStore",
    "RAGChunk",
    "RepositoryIndexer",
    "RerankerProvider",
    "RetrievalBenchmarkReport",
    "RetrievalMode",
    "SearchResult",
    "SparseEmbeddingProvider",
    "SparseVectorData",
    "chunk_code_file",
    "chunk_doc_file",
    "chunk_markdown",
    "detect_code_language",
    "format_benchmark_markdown",
    "get_git_changed_files",
    "is_doc_file",
    "run_default_benchmark",
    "run_retrieval_benchmark",
]
