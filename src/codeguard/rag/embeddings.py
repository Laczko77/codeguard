"""Local zero-cost dense and sparse (BM25/symbol) embedding providers."""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from typing import Any, Protocol

from pydantic import BaseModel, Field

_IDENT_RE = re.compile(r"[A-Za-z0-9_./:-]+")
_CAMEL_SPLIT_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")


class SparseVectorData(BaseModel):
    """Sparse vector indices and weights compatible with Qdrant SparseVector."""

    indices: list[int] = Field(default_factory=list)
    values: list[float] = Field(default_factory=list)


class EmbeddingProvider(Protocol):
    """Protocol for dense text/code embedding generators."""

    @property
    def dimension(self) -> int:
        """Dimensionality of output vectors."""
        ...

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of document strings."""
        ...

    def embed_query(self, text: str) -> list[float]:
        """Embed a single search query."""
        ...


class SparseEmbeddingProvider(Protocol):
    """Protocol for sparse BM25/symbol vector generators."""

    def embed_sparse_documents(self, texts: list[str]) -> list[SparseVectorData]:
        """Embed a batch of documents into sparse vectors."""
        ...

    def embed_sparse_query(self, text: str) -> SparseVectorData:
        """Embed a single query into a sparse vector."""
        ...


def tokenize_code_and_text(text: str) -> list[str]:
    """Tokenize code/docs preserving exact symbols plus split snake_case/camelCase terms."""
    tokens: list[str] = []
    for raw in _IDENT_RE.findall(text):
        lowered = raw.lower()
        tokens.append(lowered)

        # Split snake_case, kebab-case, dot paths, slashes
        for part in re.split(r"[._/:-]+", raw):
            if not part:
                continue
            tokens.append(part.lower())
            # Also split camelCase / PascalCase subwords
            for sub in _CAMEL_SPLIT_RE.split(part):
                if len(sub) >= 2:
                    tokens.append(sub.lower())
    return tokens


class CodeBM25SparseEmbedder:
    """Zero-cost deterministic code-aware BM25/symbol sparse vectorizer."""

    def __init__(self, *, vocab_buckets: int = 1_000_003) -> None:
        self._buckets = vocab_buckets

    def _hash_token(self, token: str) -> int:
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=4).digest()
        return int.from_bytes(digest, "little") % self._buckets

    def _vectorize(self, text: str, *, is_query: bool) -> SparseVectorData:
        tokens = tokenize_code_and_text(text)
        if not tokens:
            return SparseVectorData()

        tf_counts = Counter(tokens)
        doc_len_norm = 1.0 + 0.25 * math.log1p(len(tokens))
        bucket_weights: dict[int, float] = {}

        for token, count in tf_counts.items():
            idx = self._hash_token(token)
            # Sublinear BM25-style TF weight; exact multi-part identifiers get slight boost.
            tf_weight = 1.0 + math.log(count)
            symbol_boost = 1.4 if ("_" in token or "/" in token) else 1.0
            weight = (tf_weight * symbol_boost) / (1.0 if is_query else doc_len_norm)
            bucket_weights[idx] = bucket_weights.get(idx, 0.0) + weight

        sorted_items = sorted(bucket_weights.items(), key=lambda pair: pair[0])
        return SparseVectorData(
            indices=[idx for idx, _ in sorted_items],
            values=[round(val, 6) for _, val in sorted_items],
        )

    def embed_sparse_documents(self, texts: list[str]) -> list[SparseVectorData]:
        """Generate sparse BM25/symbol vectors for documents."""
        return [self._vectorize(t, is_query=False) for t in texts]

    def embed_sparse_query(self, text: str) -> SparseVectorData:
        """Generate a sparse BM25/symbol vector for a search query."""
        return self._vectorize(text, is_query=True)


class FastEmbedSparseProvider:
    """Optional Qdrant/bm25 sparse embedder backed by FastEmbed."""

    def __init__(self, model_name: str = "Qdrant/bm25") -> None:
        self.model_name = model_name
        self._model: Any = None

    def _get_model(self) -> Any:
        if self._model is None:
            from fastembed import SparseTextEmbedding

            self._model = SparseTextEmbedding(model_name=self.model_name)
        return self._model

    def embed_sparse_documents(self, texts: list[str]) -> list[SparseVectorData]:
        """Generate sparse vectors using FastEmbed SparseTextEmbedding."""
        if not texts:
            return []
        model = self._get_model()
        return [
            SparseVectorData(indices=vec.indices.tolist(), values=vec.values.tolist())
            for vec in model.embed(texts)
        ]

    def embed_sparse_query(self, text: str) -> SparseVectorData:
        """Generate a sparse query vector using FastEmbed SparseTextEmbedding."""
        model = self._get_model()
        vec = next(iter(model.query_embed(text)))
        return SparseVectorData(indices=vec.indices.tolist(), values=vec.values.tolist())


class FastEmbedProvider:
    """Free local CPU embedding provider backed by `fastembed` (ONNX Runtime)."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5") -> None:
        self.model_name = model_name
        self._model: Any = None
        self._dimension: int | None = None

    def _get_model(self) -> Any:
        if self._model is None:
            from fastembed import TextEmbedding

            self._model = TextEmbedding(model_name=self.model_name)
        return self._model

    @property
    def dimension(self) -> int:
        """Return embedding vector dimension (probed lazily on first call)."""
        if self._dimension is None:
            probe = self.embed_query("dimension probe")
            self._dimension = len(probe)
        return self._dimension

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Generate normalized dense embeddings for a list of documents."""
        if not texts:
            return []
        model = self._get_model()
        vectors = [vec.tolist() for vec in model.embed(texts)]
        if vectors and self._dimension is None:
            self._dimension = len(vectors[0])
        return vectors

    def embed_query(self, text: str) -> list[float]:
        """Generate a dense embedding for a single search query."""
        model = self._get_model()
        vectors = list(model.query_embed(text))
        vec = vectors[0].tolist()
        if self._dimension is None:
            self._dimension = len(vec)
        return list(vec)


class DeterministicHashEmbedder:
    """Lightweight offline bag-of-trigrams embedder for fast unit tests without downloads."""

    def __init__(self, dimension: int = 64) -> None:
        self._dimension = dimension

    @property
    def dimension(self) -> int:
        """Vector dimensionality."""
        return self._dimension

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self._dimension
        lowered = text.lower()
        tokens = lowered.split()
        features = list(tokens)
        for token in tokens:
            for i in range(max(1, len(token) - 2)):
                features.append(token[i : i + 3])

        for feat in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % self._dimension
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign

        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0:
            vec = [v / norm for v in vec]
        return vec

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed documents deterministically."""
        return [self._embed_one(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        """Embed a query deterministically."""
        return self._embed_one(text)
