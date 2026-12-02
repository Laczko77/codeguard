# CodeGuard AI

**Automatizált Multi-Agent Code Review & Dokumentáció-szinkronizáló Ágens** CI/CD folyamatokhoz (GitHub Actions, GitHub App, opcionális GitLab webhook/API adapter).

A CodeGuard AI minden megnyitott vagy frissített Pull Request / Merge Request esetén kódbázis-szintű kontextussal (`Tree-sitter` AST + `Qdrant` hibrid RAG) elemzi a diffet, felderíti a kritikus logikai, konkurencia- és biztonsági hibákat (OWASP Top 10), valamint felismeri az elavuló műszaki dokumentációkat (`README.md`, `docs/`, OpenAPI).

---

## Főbb képességek

- **Multi-Agent LangGraph Állapotgép:** 4 specializált csomópont (`Triage & Context`, `Code & Security Reviewer`, `Doc-Sync`, `Critic & Deduplicator`), max 8 iterációs korláttal.
- **Kód-tudatos Hibrid RAG + CPU Reranker:** `Tree-sitter` AST darabolás (`Python`, `TypeScript/JavaScript`, `Java/Kotlin`, `C#/.NET`), Markdown/OpenAPI darabolás, kettős Qdrant gyűjtemény (`code_chunks`, `doc_chunks`), dense + BM25/szimbólum RRF hibrid keresés és ingyenes lokális CPU reranking (`fastembed` / `BAAI/bge-reranker-base`).
- **Free-Tier LLM Router & Szerepkör-alapú Routing:** Google Gemini Free Tier, Groq, GitHub Models és lokális Ollama támogatása automatikus fallbackkel (`429`/`5xx`/timeout), valamint gyors/finomhangolt modell-routinggal a Triage és Critic lépésekhez.
- **Biztonság & `fail-open` garancia:**
  - `Gitleaks` + determinisztikus regex/entrópia Secret & PII maszkoló az LLM-hívások előtt.
  - `<untrusted_diff>` / `<untrusted_context>` XML izoláció és prompt-injection semlegesítés.
  - Determinisztikus diff sorszám-validátor a hallucinált inline kommentek kiszűrésére.
  - `fail-open` végrehajtás: a bot hibája soha nem blokkolhatja a PR merge-et (`exit 0`).
- **LLMOps, Evals & Fine-tuning:** Langfuse tracing és 👍/👎 / elfogadott `suggestion` feedback visszacsatolás, 36 PR-os Golden Dataset + DeepEval CI pipeline, maszkos JSONL tanítóadat-export és kísérleti QLoRA (`Qwen2.5-Coder-7B`) finomhangolási pipeline.
- **Skálázható Webhook + Async Sor:** FastAPI HMAC-SHA256 webhook szerver (`POST /webhooks/github`, `POST /webhooks/gitlab`), Redis aszinkron feldolgozó sor (`worker_concurrency=20`) és repo-szintű napi/havi token-kvóta védelem.

---

## Architektúra

```mermaid
flowchart TD
    A[GitHub / GitLab PR Event] --> B[GitHub Action / FastAPI Webhook]
    B --> C[Safety Guardrail: Secret Scanner & Prompt Injection Check]
    C --> D[LangGraph Multi-Agent Core]
    D --> E[Triage & Context Agent]
    E <--> F[(Qdrant Hybrid DB: Dense + BM25 + Reranker)]
    E --> G[Code & Security Reviewer]
    E --> H[Doc-Sync Agent]
    G --> I[Critic & Deduplicator Agent]
    H --> I
    I --> J[Deterministic Diff Line Validator]
    J --> K[GitHub / GitLab Inline Suggestions & Summary]
    D -.-> L[Langfuse Tracing & Feedback Loop]
```

---

## Telepítés és Free-Tier Beüzemelés

### 1. Környezeti változók beállítása
Másold le a [.env.example](./.env.example) fájlt `.env` névre, majd add meg az ingyenes API kulcsaidat (vagy használj lokális Ollama-t):

```bash
cp .env.example .env
```

Ajánlott free-tier beállítás:
- **Elsődleges LLM:** `CODEGUARD_LLM_PRIMARY_PROVIDER=gemini` (`CODEGUARD_GEMINI_API_KEY=...`)
- **Fallback LLM:** `CODEGUARD_LLM_FALLBACK_PROVIDER=groq` (`CODEGUARD_GROQ_API_KEY=...`)
- **Lokális opció (Zero Data Retention):** indítsd el a Docker Compose `local-llm` profilját (`ollama`), és állítsd be a `CODEGUARD_LLM_PRIMARY_PROVIDER=ollama` értéket.
- **Vektoradatbázis:** lokális Qdrant (`docker compose up -d qdrant`) vagy Qdrant Free Cloud (`CODEGUARD_QDRANT_URL` + `CODEGUARD_QDRANT_API_KEY`).
- **Observability:** Langfuse Free Hobby Cloud (`CODEGUARD_LANGFUSE_ENABLED=true`).

> **Adatvédelmi megjegyzés:** Mivel az ingyenes felhős API-k nem biztosítanak vállalati Zero Data Retention (ZDR) szerződést, a CodeGuard minden LLM-hívás előtt kötelezően lefuttatja a titkos kulcs és PII maszkolást (`[REDACTED_SECRET]`, `[REDACTED_PII]`). Érzékeny vállalati kódbázishoz lokális Ollama/VPC modell ajánlott.

### 2. Futtatás Dockerrel (ajánlott)

```bash
# Fejlesztői image felépítése
docker compose --profile dev build dev

# Teljes teszt- és ellenőrző csomag futtatása
docker compose run --rm dev sh -c "pytest -v && ruff check . && mypy src"

# Qdrant + Redis elindítása lokálisan
docker compose up -d qdrant redis
```

### 3. CLI Parancsok

| Parancs | Leírás |
| :--- | :--- |
| `codeguard doctor` | Konfiguráció és hitelesítő adatok ellenőrzése |
| `codeguard index --repo-path .` | Teljes repó AST + dokumentáció indexelése Qdrantba |
| `codeguard index --incremental` | Csak a változott/törölt fájlok frissítése (`main` merge után) |
| `codeguard search "query"` | Hibrid (`dense` + `BM25`) + rerank keresés a repóban |
| `codeguard review --diff-file pr.diff --dry-run` | PR diff elemzése posztolás nélkül |
| `codeguard command --event-path event.json` | `/codeguard review|doc-update|ignore|explain` parancs kezelése |
| `codeguard feedback --repo owner/repo --pr 42` | 👍/👎 reakciók és elfogadott javaslatok küldése Langfuse-ba |
| `codeguard benchmark --top-k 1` | Retrieval Baseline vs. Hibrid+Reranker benchmark |
| `codeguard eval [--offline-smoke]` | 36 PR-os Golden Dataset DeepEval minőségi kapu |
| `codeguard kpi-audit` | PRD KPI-audit (Precision, Recall, FPR, Doc-Sync, P95, Cost) |
| `codeguard export-dataset --output-dir artifacts/ft` | Maszkolt JSONL tanítóadat exportálása Langfuse-ból / Golden Datasetből |
| `codeguard ab-eval` | A/B benchmark (Nagy API modell vs. finomhangolt 7B–8B modell) |
| `codeguard serve --redis` | FastAPI Webhook szerver indítása (`/webhooks/github`, `/webhooks/gitlab`) |
| `codeguard worker --concurrency 20 --redis` | Aszinkron PR elemző worker pool (≥ 20 párhuzamos PR) |

---

## Repo-szintű konfiguráció (`.codeguard.yaml`)

Helyezz el egy `.codeguard.yaml` fájlt a célrepó gyökerében a szabályok testreszabásához:

```yaml
exclude_paths:
  - "legacy/**"
  - "generated/**"
custom_rules:
  - "Every public API handler must validate tenant_id authorization."
ignore_rules:
  - "todo comment"
max_comments: 5
min_severity: HIGH   # CRITICAL | HIGH | MEDIUM | NIT
doc_sync_enabled: true
```

Érvénytelen `.codeguard.yaml` esetén a CodeGuard figyelmeztetést naplóz és biztonságosan visszaáll az alapértelmezett beállításokra.

---

## Mérési Riportok (Offline Smoke Baseline)

Az alábbi eredmények a beépített determinisztikus offline smoke futtatókkal és tesztkészletekkel mérve (`codeguard-dev` konténerben, 55/55 zöld unit/integrációs teszt mellett):

### 1. Retrieval Benchmark (`python -m codeguard.cli benchmark --top-k 1`)

| Mode | Recall@1 | MRR | Hit@1 | Avg Latency (ms) |
| :--- | :---: | :---: | :---: | :---: |
| `dense_baseline` | 100.00% | 1.000 | 100.00% | 0.91 |
| `hybrid_rrf` | 100.00% | 1.000 | 100.00% | 1.67 |
| `hybrid_reranked` | 100.00% | 1.000 | 100.00% | 5.32 |

### 2. DeepEval & KPI Audit (`python -m codeguard.cli kpi-audit`)

| KPI | Mért érték (Offline Smoke) | PRD Cél |
| :--- | :---: | :---: |
| Precision | 100.00% | >= 80.00% |
| Bug Recall | 100.00% | >= 80.00% |
| False Positive Rate | 0.00% | < 15.00% |
| Doc-Sync Accuracy | 100.00% | >= 85.00% |
| P95 Latency (< 300 lines) | 0.0002s | < 60.0s |
| Avg Cost / PR | $0.0000 | < $0.1500 |

### 3. Kísérleti QLoRA A/B Benchmark (`python -m codeguard.cli ab-eval`)

| Metrika | Variant A (`Large API Model`) | Variant B (`Fine-tuned Qwen2.5-Coder-7B`) |
| :--- | :---: | :---: |
| Precision / Recall | 100.00% / 100.00% | 100.00% / 100.00% |
| False Positive Rate | 0.00% | 0.00% |
| Schema Compliance | 100.00% | 100.00% |
| Est. Cost / PR (modelezett) | $0.1200 | $0.0150 (`-87.5%`) |

*(Élő LLM kiértékeléshez add meg a `CODEGUARD_GEMINI_API_KEY` vagy `CODEGUARD_GROQ_API_KEY` kulcsot, és futtasd a `python -m codeguard.cli eval` parancsot `--offline-smoke` nélkül. A Colab/Kaggle T4 GPU-s QLoRA tanításhoz lásd: [scripts/finetune_qlora.py](./scripts/finetune_qlora.py).)*
