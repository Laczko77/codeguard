"""Unit tests for Epic 2.2: Hybrid Search (Dense + BM25), Reranking, and Benchmark."""

from __future__ import annotations

import sys
from types import ModuleType

from codeguard.cli import main
from codeguard.config import Settings
from codeguard.rag.benchmark import format_benchmark_markdown, run_default_benchmark
from codeguard.rag.embeddings import CodeBM25SparseEmbedder, DeterministicHashEmbedder
from codeguard.rag.models import RAGChunk
from codeguard.rag.reranker import FastEmbedCrossEncoderReranker, LexicalSymbolReranker
from codeguard.rag.store import QdrantRAGStore


def test_bm25_sparse_embedder_tokenizes_symbols_and_camel_case() -> None:
    embedder = CodeBM25SparseEmbedder()
    vec = embedder.embed_sparse_query("verify_oauth2_pkce_token StripeGateway")
    assert len(vec.indices) == len(vec.values)
    assert len(vec.indices) >= 4
    assert vec.indices == sorted(vec.indices)


def test_hybrid_rrf_search_finds_exact_symbol_and_reranks() -> None:
    chunks = [
        RAGChunk.create(
            file_path="src/a.py",
            language="python",
            kind="function",
            symbol_name="generic_helper",
            start_line=1,
            end_line=3,
            content="def generic_helper(data): return data",
        ),
        RAGChunk.create(
            file_path="src/b.py",
            language="python",
            kind="function",
            symbol_name="verify_oauth2_pkce_token",
            start_line=10,
            end_line=14,
            content="def verify_oauth2_pkce_token(jwt_str: str) -> bool: return bool(jwt_str)",
        ),
    ]
    store = QdrantRAGStore.from_settings(
        Settings(_env_file=None),
        embedder=DeterministicHashEmbedder(),
        sparse_embedder=CodeBM25SparseEmbedder(),
        reranker=LexicalSymbolReranker(),
        in_memory=True,
    )
    store.upsert_chunks(store.code_collection, chunks)

    hybrid_hits = store.search(
        store.code_collection,
        "verify_oauth2_pkce_token",
        limit=2,
        mode="hybrid",
        use_reranker=True,
    )
    assert len(hybrid_hits) == 2
    assert hybrid_hits[0].chunk.symbol_name == "verify_oauth2_pkce_token"


def test_fastembed_cross_encoder_reranker_reorders_candidates(monkeypatch: object) -> None:
    class FakeCrossEncoder:
        def __init__(self, model_name: str) -> None:
            self.model_name = model_name

        def rerank(self, _query: str, documents: list[str]) -> list[float]:
            # Give higher score to second document regardless of initial order
            return [0.15 if "unrelated" in d else 0.94 for d in documents]

    fake_module = ModuleType("fastembed.rerank.cross_encoder")
    fake_module.TextCrossEncoder = FakeCrossEncoder  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "fastembed.rerank.cross_encoder", fake_module)  # type: ignore[attr-defined]

    store = QdrantRAGStore.from_settings(
        Settings(_env_file=None),
        embedder=DeterministicHashEmbedder(),
        reranker=FastEmbedCrossEncoderReranker(model_name="BAAI/bge-reranker-base"),
        in_memory=True,
    )
    chunks = [
        RAGChunk.create(
            file_path="src/u.py",
            language="python",
            kind="function",
            symbol_name="unrelated",
            start_line=1,
            end_line=2,
            content="def unrelated(): pass",
        ),
        RAGChunk.create(
            file_path="src/t.py",
            language="python",
            kind="function",
            symbol_name="target_auth",
            start_line=1,
            end_line=2,
            content="def target_auth(): return True",
        ),
    ]
    store.upsert_chunks(store.code_collection, chunks)

    hits = store.search(store.code_collection, "target_auth", limit=2, mode="hybrid")
    assert hits[0].chunk.symbol_name == "target_auth"
    assert hits[0].score == 0.94


def test_retrieval_benchmark_hybrid_reranked_beats_or_matches_baseline(capsys: object) -> None:
    report = run_default_benchmark(k=3)
    assert report.baseline.total_queries == 7
    assert report.hybrid_reranked.recall_at_k >= report.baseline.recall_at_k
    assert report.hybrid_reranked.mrr >= report.baseline.mrr

    md = format_benchmark_markdown(report)
    assert "dense_baseline" in md
    assert "hybrid_reranked" in md

    assert main(["benchmark", "--top-k", "3"]) == 0
    cli_out = capsys.readouterr().out  # type: ignore[attr-defined]
    assert "Retrieval Benchmark" in cli_out
