"""Unit and integration tests for Epic 1.3: Tree-sitter AST, Doc chunking, Qdrant & Indexer."""

from __future__ import annotations

import subprocess
from pathlib import Path

import yaml

from codeguard.config import Settings
from codeguard.rag.ast_chunker import chunk_code_file
from codeguard.rag.doc_chunker import chunk_doc_file
from codeguard.rag.embeddings import DeterministicHashEmbedder
from codeguard.rag.indexer import RepositoryIndexer, get_git_changed_files
from codeguard.rag.store import QdrantRAGStore


def test_ast_chunker_python() -> None:
    code = '''\
class AuthService:
    @staticmethod
    def verify_token(token: str) -> bool:
        return len(token) > 10

async def fetch_user(user_id: int) -> dict:
    return {"id": user_id}
'''
    chunks = chunk_code_file("src/auth.py", code)
    by_name = {(c.kind, c.symbol_name): c for c in chunks}

    assert ("class", "AuthService") in by_name
    assert ("method", "verify_token") in by_name
    assert by_name[("method", "verify_token")].parent_symbol == "AuthService"
    assert "@staticmethod" in by_name[("method", "verify_token")].content
    assert ("function", "fetch_user") in by_name
    assert by_name[("function", "fetch_user")].start_line == 6
    assert by_name[("function", "fetch_user")].end_line == 7


def test_ast_chunker_typescript_and_javascript() -> None:
    ts_code = """\
export interface UserProfile {
    id: string;
    email: string;
}

export class UserRepo {
    findById(id: string): UserProfile | null {
        return null;
    }
}

export const formatUser = (user: UserProfile): string => {
    return user.id;
};
"""
    chunks = chunk_code_file("web/user.ts", ts_code)
    symbols = {(c.kind, c.symbol_name) for c in chunks}
    assert ("interface", "UserProfile") in symbols
    assert ("class", "UserRepo") in symbols
    assert ("method", "findById") in symbols
    assert ("function", "formatUser") in symbols

    js_code = """\
function computeSum(a, b) {
    return a + b;
}
"""
    js_chunks = chunk_code_file("web/math.js", js_code)
    assert any(c.symbol_name == "computeSum" and c.kind == "function" for c in js_chunks)


def test_ast_chunker_java_and_kotlin() -> None:
    java_code = """\
public interface PaymentGateway {
    boolean charge(long cents);
}

public class StripeGateway implements PaymentGateway {
    public boolean charge(long cents) {
        return cents > 0;
    }
}
"""
    java_chunks = chunk_code_file("src/StripeGateway.java", java_code)
    java_symbols = {(c.kind, c.symbol_name) for c in java_chunks}
    assert ("interface", "PaymentGateway") in java_symbols
    assert ("class", "StripeGateway") in java_symbols
    assert ("method", "charge") in java_symbols

    kotlin_code = """\
interface CacheStore {
    fun get(key: String): String?
}

class MemoryCache : CacheStore {
    override fun get(key: String): String? {
        return null
    }
}

fun topLevelHelper(x: Int): Int {
    return x * 2
}
"""
    kt_chunks = chunk_code_file("src/Cache.kt", kotlin_code)
    kt_symbols = {(c.kind, c.symbol_name) for c in kt_chunks}
    assert ("interface", "CacheStore") in kt_symbols
    assert ("class", "MemoryCache") in kt_symbols
    assert ("function", "topLevelHelper") in kt_symbols


def test_ast_chunker_csharp() -> None:
    cs_code = """\
public interface IOrderService {
    void PlaceOrder(int orderId);
}

public class OrderService : IOrderService {
    public void PlaceOrder(int orderId) {
        System.Console.WriteLine(orderId);
    }
}
"""
    cs_chunks = chunk_code_file("Services/OrderService.cs", cs_code)
    cs_symbols = {(c.kind, c.symbol_name) for c in cs_chunks}
    assert ("interface", "IOrderService") in cs_symbols
    assert ("class", "OrderService") in cs_symbols
    assert ("method", "PlaceOrder") in cs_symbols


def test_doc_chunker_markdown_and_openapi() -> None:
    md = """\
# Overview
Intro text.

## Setup
Run the script:
```bash
# Not a markdown heading
echo "hello"
```

### Env Vars
Set `CODEGUARD_GEMINI_API_KEY`.
"""
    md_chunks = chunk_doc_file("README.md", md)
    assert [c.symbol_name for c in md_chunks] == [
        "Overview",
        "Overview > Setup",
        "Overview > Setup > Env Vars",
    ]
    assert "# Not a markdown heading" in md_chunks[1].content

    openapi_yaml = """\
openapi: 3.0.3
info:
  title: CodeGuard API
  version: 1.0.0
paths:
  /health:
    get:
      summary: Health check
components:
  schemas:
    ReviewFinding:
      type: object
"""
    api_chunks = chunk_doc_file("docs/openapi.yaml", openapi_yaml)
    kinds = {(c.kind, c.symbol_name) for c in api_chunks}
    assert ("doc_section", "info:CodeGuard API") in kinds
    assert ("openapi_endpoint", "GET /health") in kinds
    assert ("openapi_schema", "ReviewFinding") in kinds


def test_qdrant_dual_collections_and_incremental_indexing(tmp_path: Path) -> None:
    repo = tmp_path / "sample_repo"
    (repo / "src").mkdir(parents=True)
    (repo / "docs").mkdir(parents=True)
    (repo / "dist").mkdir(parents=True)

    (repo / "src" / "auth.py").write_text(
        "def authenticate_legacy_user(token: str) -> bool:\n    return token == 'ok'\n",
        encoding="utf-8",
    )
    (repo / "docs" / "architecture.md").write_text(
        "# Authentication\nUses token verification in authenticate_legacy_user.\n",
        encoding="utf-8",
    )
    (repo / "dist" / "bundle.js").write_text("function ignored() {}", encoding="utf-8")

    settings = Settings(_env_file=None)
    store = QdrantRAGStore.from_settings(
        settings,
        embedder=DeterministicHashEmbedder(),
        in_memory=True,
    )
    indexer = RepositoryIndexer(store)

    stats1 = indexer.index_repository(repo)
    assert stats1.indexed_files == 2
    assert stats1.skipped_files == 1
    assert stats1.code_chunks_upserted >= 1
    assert stats1.doc_chunks_upserted == 1

    code_hits = store.search(store.code_collection, "authenticate_legacy_user", limit=3)
    assert len(code_hits) >= 1
    assert code_hits[0].chunk.symbol_name == "authenticate_legacy_user"

    doc_hits = store.search(store.docs_collection, "Authentication token verification", limit=3)
    assert len(doc_hits) == 1
    assert doc_hits[0].chunk.file_path == "docs/architecture.md"

    # Modify src/auth.py and delete docs/architecture.md incrementally (CG-110)
    (repo / "src" / "auth.py").write_text(
        "def verify_oauth_jwt(jwt_token: str) -> bool:\n    return bool(jwt_token)\n",
        encoding="utf-8",
    )
    (repo / "docs" / "architecture.md").unlink()

    stats2 = indexer.index_paths(
        repo,
        paths=["src/auth.py"],
        deleted_paths=["docs/architecture.md"],
    )
    assert stats2.indexed_files == 1
    assert stats2.deleted_files == 1

    updated_code_hits = store.search(store.code_collection, "authenticate_legacy_user", limit=5)
    assert all(
        hit.chunk.symbol_name != "authenticate_legacy_user" for hit in updated_code_hits
    )
    assert any(hit.chunk.symbol_name == "verify_oauth_jwt" for hit in updated_code_hits)

    assert store.search(store.docs_collection, "Authentication", limit=5) == []


def test_get_git_changed_files_and_index_workflow(monkeypatch: object) -> None:
    def fake_run(*_args: object, **_kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(
            args=["git"],
            returncode=0,
            stdout="M\tsrc/app.py\nA\tdocs/guide.md\nD\tsrc/old.py\nR100\tsrc/a.py\tsrc/b.py\n",
            stderr="",
        )

    monkeypatch.setattr("codeguard.rag.indexer.subprocess.run", fake_run)  # type: ignore[attr-defined]
    changed, deleted = get_git_changed_files(".", "HEAD~1", "HEAD")
    assert changed == ["src/app.py", "docs/guide.md", "src/b.py"]
    assert deleted == ["src/old.py", "src/a.py"]

    workflow_path = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "index.yml"
    wf = yaml.safe_load(workflow_path.read_text(encoding="utf-8"))
    # PyYAML (YAML 1.1) parses unquoted `on:` as boolean True.
    on_config = wf.get("on") or wf[True]
    assert on_config["push"]["branches"] == ["main"]
    assert wf["permissions"] == {"contents": "read"}
