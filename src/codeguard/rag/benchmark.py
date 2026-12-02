"""Retrieval benchmark comparing Dense Baseline vs. Hybrid (BM25+Dense) + Reranker (CG-204)."""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Literal

from pydantic import BaseModel
from qdrant_client import QdrantClient

from codeguard.rag.ast_chunker import chunk_code_file, detect_code_language
from codeguard.rag.doc_chunker import chunk_doc_file
from codeguard.rag.embeddings import CodeBM25SparseEmbedder, DeterministicHashEmbedder
from codeguard.rag.models import RAGChunk, SearchResult
from codeguard.rag.reranker import LexicalSymbolReranker
from codeguard.rag.store import QdrantRAGStore, RetrievalMode


class BenchmarkCase(BaseModel):
    """Single retrieval evaluation query with expected source file/symbol."""

    query: str
    expected_file: str
    expected_symbol: str | None = None
    collection: Literal["code", "docs"] = "code"


class ModeMetrics(BaseModel):
    """Aggregated retrieval quality and latency metrics for one retrieval mode."""

    mode: str
    total_queries: int
    recall_at_k: float
    mrr: float
    hit_at_1: float
    avg_latency_ms: float


class RetrievalBenchmarkReport(BaseModel):
    """Comparison report between Baseline (dense) and Hybrid + Reranker retrieval."""

    k: int
    baseline: ModeMetrics
    hybrid: ModeMetrics
    hybrid_reranked: ModeMetrics
    recall_delta: float
    mrr_delta: float


DEFAULT_BENCHMARK_FILES: dict[str, str] = {
    "src/payments/stripe_gateway.py": '''\
class StripeGateway:
    def charge_legacy(self, customer_id: str, amount_cents: int) -> dict:
        return {"customer": customer_id, "amount": amount_cents}

    def charge_subscription(self, customer_id: str, plan_id: str) -> dict:
        return {"customer": customer_id, "plan": plan_id}

    def charge_idempotent(self, customer_id: str, amount_cents: int, idempotency_key: str) -> dict:
        if amount_cents <= 0:
            raise ValueError("Amount must be positive")
        return {"customer": customer_id, "amount": amount_cents, "key": idempotency_key}

    def refund_transaction(self, charge_id: str) -> bool:
        return bool(charge_id)
''',
    "src/auth/jwt_validator.py": '''\
def verify_legacy_bearer_token(token: str) -> bool:
    return len(token) > 10

def verify_oauth2_pkce_token(token: str, expected_audience: str) -> bool:
    if not token or not expected_audience:
        return False
    return token.startswith("eyJ")

def rotate_refresh_token(session_id: str) -> str:
    return f"refresh_{session_id}"
''',
    "src/db/order_repository.py": '''\
def fetch_orders_naive(conn, tenant_id: str) -> list:
    return conn.execute("SELECT * FROM orders WHERE tenant_id = ?", (tenant_id,))

def fetch_orders_with_items_batch(conn, tenant_id: str) -> list:
    # Avoids N+1 queries by prefetching line items in one JOIN
    return conn.execute("SELECT * FROM orders JOIN order_items ON ...", (tenant_id,))
''',
    "web/apiClient.ts": """\
export interface RetryPolicy {
    maxRetries: number;
    backoffMs: number;
}

export async function dispatchWebhookPlain(url: string): Promise<number> {
    return 200;
}

export async function dispatchWebhookWithHmac(url: string, secret: string): Promise<number> {
    return 202;
}
""",
    "Services/InventoryLock.cs": """\
public class InventoryLock {
    public bool CheckStockAvailability(string sku) {
        return !string.IsNullOrEmpty(sku);
    }

    public bool TryAcquireStockMutex(string sku, int quantity) {
        return quantity > 0;
    }
}
""",
    "docs/openapi.yaml": """\
openapi: 3.0.3
info:
  title: Orders API
  version: 2.0.0
paths:
  /v1/payments/charge:
    post:
      summary: Legacy payment charge endpoint
  /v2/payments/charge:
    post:
      summary: Execute idempotent payment charge with idempotency_key header
  /v2/auth/pkce/verify:
    post:
      summary: Validate OAuth2 PKCE JWT audience claim
""",
    "README.md": """\
# CodeGuard Demo Service
## Legacy Endpoints
Legacy `/v1/payments/charge` does not enforce idempotency.

## Payment Idempotency
Always pass `idempotency_key` when calling `charge_idempotent` to avoid double billing.

## Query Performance
Use `fetch_orders_with_items_batch` to prevent N+1 database queries on order listings.
""",
}

DEFAULT_BENCHMARK_CASES: tuple[BenchmarkCase, ...] = (
    BenchmarkCase(
        query="charge_idempotent idempotency_key",
        expected_file="src/payments/stripe_gateway.py",
        expected_symbol="charge_idempotent",
        collection="code",
    ),
    BenchmarkCase(
        query="verify_oauth2_pkce_token expected_audience",
        expected_file="src/auth/jwt_validator.py",
        expected_symbol="verify_oauth2_pkce_token",
        collection="code",
    ),
    BenchmarkCase(
        query="fetch_orders_with_items_batch N+1",
        expected_file="src/db/order_repository.py",
        expected_symbol="fetch_orders_with_items_batch",
        collection="code",
    ),
    BenchmarkCase(
        query="dispatchWebhookWithHmac",
        expected_file="web/apiClient.ts",
        expected_symbol="dispatchWebhookWithHmac",
        collection="code",
    ),
    BenchmarkCase(
        query="TryAcquireStockMutex",
        expected_file="Services/InventoryLock.cs",
        expected_symbol="TryAcquireStockMutex",
        collection="code",
    ),
    BenchmarkCase(
        query="/v2/payments/charge idempotency_key",
        expected_file="docs/openapi.yaml",
        expected_symbol="POST /v2/payments/charge",
        collection="docs",
    ),
    BenchmarkCase(
        query="prevent N+1 database queries fetch_orders_with_items_batch",
        expected_file="README.md",
        collection="docs",
    ),
)


def _is_relevant(result: SearchResult, case: BenchmarkCase) -> bool:
    if result.chunk.file_path != case.expected_file:
        return False
    if case.expected_symbol is not None:
        return result.chunk.symbol_name == case.expected_symbol
    return True


def _evaluate_mode(
    store: QdrantRAGStore,
    cases: Sequence[BenchmarkCase],
    *,
    label: str,
    mode: RetrievalMode,
    use_reranker: bool,
    k: int,
) -> ModeMetrics:
    hits_at_k = 0
    hits_at_1 = 0
    mrr_sum = 0.0
    total_ms = 0.0

    for case in cases:
        collection = (
            store.code_collection if case.collection == "code" else store.docs_collection
        )
        t0 = time.perf_counter()
        results = store.search(
            collection,
            case.query,
            limit=k,
            mode=mode,
            use_reranker=use_reranker,
        )
        total_ms += (time.perf_counter() - t0) * 1000.0

        rank: int | None = None
        for idx, res in enumerate(results, start=1):
            if _is_relevant(res, case):
                rank = idx
                break

        if rank is not None:
            hits_at_k += 1
            mrr_sum += 1.0 / rank
            if rank == 1:
                hits_at_1 += 1

    total = max(1, len(cases))
    return ModeMetrics(
        mode=label,
        total_queries=len(cases),
        recall_at_k=round(hits_at_k / total, 4),
        mrr=round(mrr_sum / total, 4),
        hit_at_1=round(hits_at_1 / total, 4),
        avg_latency_ms=round(total_ms / total, 2),
    )


def run_retrieval_benchmark(
    store: QdrantRAGStore,
    cases: Sequence[BenchmarkCase],
    *,
    k: int = 3,
) -> RetrievalBenchmarkReport:
    """Measure Baseline (dense) vs. Hybrid (RRF) vs. Hybrid + Reranker retrieval quality."""
    baseline = _evaluate_mode(
        store, cases, label="dense_baseline", mode="dense", use_reranker=False, k=k
    )
    hybrid = _evaluate_mode(
        store, cases, label="hybrid_rrf", mode="hybrid", use_reranker=False, k=k
    )
    hybrid_reranked = _evaluate_mode(
        store, cases, label="hybrid_reranked", mode="hybrid", use_reranker=True, k=k
    )
    return RetrievalBenchmarkReport(
        k=k,
        baseline=baseline,
        hybrid=hybrid,
        hybrid_reranked=hybrid_reranked,
        recall_delta=round(hybrid_reranked.recall_at_k - baseline.recall_at_k, 4),
        mrr_delta=round(hybrid_reranked.mrr - baseline.mrr, 4),
    )


def build_default_benchmark_store() -> QdrantRAGStore:
    """Populate an in-memory Qdrant store with the default multi-language benchmark corpus."""
    store = QdrantRAGStore(
        client=QdrantClient(":memory:"),
        embedder=DeterministicHashEmbedder(),
        sparse_embedder=CodeBM25SparseEmbedder(),
        reranker=LexicalSymbolReranker(),
        create_payload_indexes=False,
    )
    code_chunks: list[RAGChunk] = []
    doc_chunks: list[RAGChunk] = []
    for path, content in DEFAULT_BENCHMARK_FILES.items():
        if detect_code_language(path) is not None:
            code_chunks.extend(chunk_code_file(path, content))
        else:
            doc_chunks.extend(chunk_doc_file(path, content))
    store.upsert_chunks(store.code_collection, code_chunks)
    store.upsert_chunks(store.docs_collection, doc_chunks)
    return store


def run_default_benchmark(*, k: int = 3) -> RetrievalBenchmarkReport:
    """Run the built-in Baseline vs. Hybrid+Reranker retrieval benchmark."""
    store = build_default_benchmark_store()
    return run_retrieval_benchmark(store, DEFAULT_BENCHMARK_CASES, k=k)


def format_benchmark_markdown(report: RetrievalBenchmarkReport) -> str:
    """Render a concise Markdown table comparing retrieval modes."""
    rows = [report.baseline, report.hybrid, report.hybrid_reranked]
    lines = [
        f"### Retrieval Benchmark (Top-{report.k}, {report.baseline.total_queries} queries)",
        "",
        "| Mode | Recall@K | MRR | Hit@1 | Avg Latency (ms) |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for m in rows:
        lines.append(
            f"| `{m.mode}` | {m.recall_at_k:.2%} | {m.mrr:.3f} | "
            f"{m.hit_at_1:.2%} | {m.avg_latency_ms:.2f} |"
        )
    lines.extend(
        [
            "",
            f"**Improvement (Hybrid + Reranker vs. Dense Baseline):** "
            f"Recall@{report.k} delta = `{report.recall_delta:+.2%}`, "
            f"MRR delta = `{report.mrr_delta:+.3f}`",
        ]
    )
    return "\n".join(lines)
