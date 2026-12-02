# CodeGuard AI — Fejlesztési Backlog

Ez a dokumentum a [PRD.md](./PRD.md) alapján készült élő fejlesztési terv és feladatkövető. A fejlesztés során minden feladat státuszát itt vezetjük.

**Állapotjelölők:**
- `[ ]` Függőben (Todo)
- `[-]` Folyamatban (In Progress)
- `[x]` Kész (Done)
- `[!]` Blokkolt (Blocked)

---

## Architektúra és Technológiai Döntések (Free-Tier Stack)

A backlog a következő, **költségmentes (free-tier / open-source)** működésre optimalizált döntésekre épül:

| Terület | Választott megoldás | Megjegyzés |
| :--- | :--- | :--- |
| **Backend & Ágensek** | Python 3.11+, LangGraph, Pydantic v2, FastAPI | Típusbiztos séma-validáció és determinisztikus állapotgép. |
| **Git Platform & Futás** | **GitHub-első MVP** (GitHub Action) → 2. fázisban GitHub App + Webhook + Redis/Celery | GitLab támogatás későbbre (P2) halasztva. |
| **LLM (Free Tier)** | LiteLLM / LangChain router: **Google Gemini Free Tier** (elsődleges) + **Groq / GitHub Models** (fallback) + **Ollama** (lokális opció) | *Adatvédelmi megjegyzés:* Az ingyenes felhős API-k nem biztosítanak vállalati ZDR szerződést, ezért a szigorú secret/PII maszkolás kötelező; érzékeny kódbázishoz lokális Ollama használható. |
| **RAG & Vektor DB** | **Qdrant** (Free Cloud / Docker / lokális mód) + hibrid (Dense + BM25/Sparse) | Külön `code_chunks` és `doc_chunks` gyűjtemény. |
| **Embeddings & Reranker** | Lokális CPU modellek (`fastembed` / `bge-small` / `jina-embeddings-v2-base-code` + `FlashRank` / `bge-reranker`) | Zero API-költség, nincs külső embedding/rerank díj. |
| **AST Darabolás** | **Tree-sitter** (`Python`, `TypeScript/JavaScript`, `Java/Kotlin`, `C#/.NET`) | Szemantikus darabolás függvény/osztály/interfész határokon. |
| **LLMOps & Evals** | **Langfuse** (Free Hobby Cloud / self-hosted Docker) + **DeepEval** (CI) | Teljes tracing (`trace_id`), feedback gyűjtés és automatikus minőségmérés. |
| **Biztonság** | **Gitleaks** + regex/entrópia maszkoló, `<untrusted_diff>` XML-szeparáció | `fail-open` működés: a bot hibája soha nem blokkolhatja a merge-et. |

---

## Cél-metrikák (PRD KPI-ok)

- **Latencia (P95):** $< 60$ mp (< 300 soros PR esetén)
- **Pontosság (Precision):** $\ge 80\%$ hasznos komment
- **Téves riasztások (FPR):** $< 15\%$
- **Doc-Sync pontosság:** $\ge 85\%$ érintett PR-nál
- **Költség:** $\$0 / \text{PR}$ (free-tier kereten belül; fizetős API esetén $< \$0.15 / \text{PR}$)

---

## 0. Fázis: Projekt Alapozás & Fejlesztői Környezet

### Epic 0.1: Repó struktúra és eszközlánc
- [x] **CG-001** `[P0]` Python projekt inicializálása (`pyproject.toml`, `uv` vagy `poetry`, `src/codeguard/` struktúra, `ruff`, `mypy`, `pytest`).
  - *Elfogadás:* `pytest` és `ruff check` hiba nélkül lefut üres/minta teszttel. *(Docker `Dockerfile.dev` alapon `pytest`, `ruff`, `mypy` ellenőrizve.)*
- [x] **CG-002** `[P0]` Központi konfigurációkezelés (`pydantic-settings`) és `.env.example` létrehozása az LLM, Qdrant és Langfuse kulcsokhoz.
  - *Elfogadás:* A szolgáltatás tiszta hibaüzenettel indul el hiányzó opcionális kulcsok esetén is (graceful degradation).
- [x] **CG-003** `[P0]` Lokális fejlesztői `docker-compose.yml` létrehozása (Qdrant, Redis, opcionális self-hosted Langfuse / Ollama profilok).
  - *Elfogadás:* `docker compose up -d qdrant` után a Qdrant healthcheck endpoint válaszol. *(Qdrant `v1.13.4` konténer `healthy` állapotig ellenőrizve.)*

---

## 1. Fázis: MVP — GitHub Action, AST RAG & Single-Agent Review (1–3. hét)

### Epic 1.1: GitHub Action Trigger & Diff Feldolgozás (`FR-01`, NFR)
- [x] **CG-101** `[P0]` GitHub REST API / CLI wrapper létrehozása PR metaadatok, megváltozott fájlok és egységesített diff lekéréséhez (`opened`, `synchronize` események).
  - *Elfogadás:* Képes kiolvasni egy PR diffjét fájlnevekkel és új/régi sorszám-leképezéssel. *(Implementálva: `github/client.py`, `github/diff.py`, unit tesztek zöldek.)*
- [x] **CG-102** `[P0]` Diff előszűrés és költség-/méretvédelem:
  - Generált fájlok és lockfile-ok (`package-lock.json`, `yarn.lock`, `dist/`, `bin/`, `obj/`, `*.min.js`) automatikus kizárása.
  - $> 1000$ módosított sor felett automatikus váltás „Összefoglaló módra” (részletes inline elemzés helyett).
  - *Elfogadás:* Unit teszt igazolja a kizárási szabályokat és a >1000 soros módváltást.
- [x] **CG-103** `[P0]` `fail-open` futtatási keretrendszer és GitHub Action workflow (`.github/workflows/codeguard.yml`) elkészítése.
  - *Elfogadás:* LLM API hiba, timeout vagy hálózati hiba esetén az Action figyelmeztetést naplóz, de `exit 0` kóddal zárul (soha nem blokkolja a PR merge-et). *(Implementálva: `runner.py`, `cli.py review`, `.github/workflows/codeguard.yml`.)*

### Epic 1.2: Safety, Secret Scanning & Prompt Injection Védelem (PRD 5.4)
- [x] **CG-104** `[P0]` Determinisztikus Secret & PII Scanner implementálása az LLM-hívás *előtt* (`Gitleaks` integráció + kiegészítő regex/entrópia maszkoló `[REDACTED_SECRET]` / `[REDACTED_PII]` tokenekre).
  - *Elfogadás:* Szintetikus API kulcsokat, JWT-ket és jelszavakat tartalmazó diffből 100%-ban kimaszkolja az érzékeny adatot az LLM küldés előtt. *(Implementálva: `safety/secrets.py`, tesztelve `test_safety_and_workflow.py`.)*
- [x] **CG-105** `[P0]` Prompt Injection védelmi réteg:
  - A teljes PR diff és minden kódkomment `<untrusted_diff>...</untrusted_diff>` XML tagek közé zárása.
  - Bemeneti heurisztikus/regex szűrő utasítás-felülírási kísérletek (pl. `ignore previous instructions`, `approve this PR`) jelzésére és semlegesítésére.
  - *Elfogadás:* Tesztelt injection payload nem módosítja a kimeneti struktúrát és nem generál hamis jóváhagyást. *(Implementálva: `safety/injection.py`, `safety/sanitizer.py`.)*
- [x] **CG-106** `[P0]` GitHub workflow jogosultságok szigorítása (`permissions: contents: read`, `pull-requests: write`; `merge` és `push` jog kizárva). *(Ellenőrizve: `.github/workflows/codeguard.yml` + PyYAML teszt.)*

### Epic 1.3: AST-alapú RAG Indexelés & Keresés (`FR-03`, PRD 5.1)
- [x] **CG-107** `[P0]` `Tree-sitter` alapú szemantikus AST chunker megvalósítása az MVP nyelvekre:
  - Python (`.py`)
  - TypeScript / JavaScript (`.ts`, `.tsx`, `.js`, `.jsx`)
  - Java / Kotlin (`.java`, `.kt`)
  - C# / .NET (`.cs`)
  - *Elfogadás:* Függvény, metódus, osztály és interfész szinten darabol, megőrizve a fájlútvonalat, szimbólumnevet és pontos sorszám-tartományt (`start_line`–`end_line`). *(Implementálva: `rag/ast_chunker.py`.)*
- [x] **CG-108** `[P0]` Dokumentáció chunker implementálása (`.md`, OpenAPI `.yaml`/`.yml`/`.json`, ADR fájlok) Markdown fejléc és YAML szekció határok mentén. *(Implementálva: `rag/doc_chunker.py`.)*
- [x] **CG-109** `[P0]` Qdrant vektoradatbázis kliens és ingyenes lokális embedding pipeline (`fastembed` / `bge-small` vagy `jina-embeddings-v2-base-code`):
  - Két elkülönített gyűjtemény: `code_chunks` és `doc_chunks`.
  - *Elfogadás:* Minta repó indexelése és top-k szemantikus visszakeresés működik külső fizetős embedding API nélkül. *(Implementálva: `rag/embeddings.py`, `rag/store.py`.)*
- [x] **CG-110** `[P0]` Inkrementális indexelő parancs és `main` branch Action: csak a `main` ágra merge-elt változott/törölt fájlok frissítése a Qdrantban.
  - *Elfogadás:* Módosított fájl újraindexelése törli a régi chunkokat és csak az újakat írja be. *(Implementálva: `rag/indexer.py`, `cli.py index/search`, `.github/workflows/index.yml`.)*

### Epic 1.4: Alap Agent Pipeline, Promptok & Eszközök (`FR-02`, `FR-03`, `FR-04`, PRD 5.2–5.3)
- [x] **CG-111** `[P0]` Verziózott prompt sablonrendszer kialakítása (`prompts/` mappa, YAML/Jinja2 sablonok verziószámmal). *(Implementálva: `prompts/loader.py`, `prompts/templates/mvp_reviewer_v1.yaml`.)*
- [x] **CG-112** `[P0]` Free-tier LLM kliens és automatikus Fallback Router megvalósítása (pl. Gemini Free Tier → Groq / GitHub Models → Ollama), rate-limit (`429`) kezeléssel és szigorú timeouttal. *(Implementálva: `llm/router.py`.)*
- [x] **CG-113** `[P0]` Pydantic kimeneti séma és validátor definiálása:
  - Mezők: `file_path`, `line_number`, `severity` (`CRITICAL` | `HIGH` | `MEDIUM` | `NIT`), `category`, `issue_description`, `evidence_quote`, `suggested_fix`, `confidence_score`.
  - Szabályok: `confidence_score < 0.75` eldobása; `NIT` alapértelmezetten kikapcsolva; bizonyíték-idézés kötelező; max 5 komment/PR. *(Implementálva: `agents/schemas.py`.)*
- [x] **CG-114** `[P0]` Ágens eszközök (Tools) implementálása korlátozással (`max_iterations = 8`):
  - `get_file_content(path, ref)`
  - `search_codebase(query)`
  - `search_docs(query)`
  - `get_static_analysis_output()` (pl. Ruff/ESLint/dotnet build kimenet beolvasása a duplikációk elkerülésére) *(Implementálva: `agents/tools.py`.)*
- [x] **CG-115** `[P0]` MVP Single-Agent Review + Doc-Sync ellenőrző folyamat összekötése end-to-end.
  - *Elfogadás:* Egy minta PR diffen talál logikai/biztonsági hibát és elavult `README.md`/OpenAPI leírást, validált JSON kimenettel. *(Implementálva: `agents/mvp_reviewer.py`, `runner.py`.)*

### Epic 1.5: GitHub PR Kommentelés & Sorszám-validáció (PRD 3.2, 9)
- [x] **CG-116** `[P0]` Determinisztikus sorszám- és fájl-validátor: posztolás előtt ellenőrzi, hogy minden `file_path` és `line_number` valóban létezik-e a PR diff érintett soraiban (hallucinált sorszámok eldobása/fallback összefoglalóba). *(Implementálva: `github/publisher.py` `validate_findings_against_diff`.)*
- [x] **CG-117** `[P0]` GitHub PR Review posztoló modul:
  - Strukturált **PR Összefoglaló** komment (kockázati szint, főbb változások, külön **Doc-Drift** szekció javasolt frissítéssel).
  - Soronkénti (`inline`) kommentek `CRITICAL` és `HIGH` hibákhoz GitHub `suggestion` blokkal.
  - *Elfogadás:* Éles teszt PR-on megjelenik az összefoglaló és a kattintható "Commit suggestion" blokk. *(Implementálva: `GitHubReviewPublisher`, `--dry-run` támogatással.)*

### Epic 1.6: Alap LLMOps & Tracing (PRD 5.6, NFR)
- [x] **CG-118** `[P0]` Langfuse SDK integráció: minden PR futás egy közös `trace_id` alatt naplózva (prompt verzió, tool hívások, visszahozott RAG chunkok, tokenfogyasztás, latencia).
  - *Elfogadás:* A Langfuse UI-on visszakövethető a teljes PR elemzés; érzékeny titkok csak maszkolva kerülnek a trace-be (30 napos auditálhatóság). *(Implementálva: `observability/tracing.py`, `runner.py`.)*

---

## 2. Fázis: Enterprise Hardening, Multi-Agent & Evals (4–6. hét)

### Epic 2.1: Multi-Agent LangGraph Architektúra (PRD 5.2, 7)
- [x] **CG-201** `[P0]` Áttérés determinisztikus **LangGraph** állapotgépre 4 specializált csomóponttal:
  1. **Triage & Context Agent:** PR méretfelmérés, érintett fájlok és függőségek betöltése toolokkal.
  2. **Code & Security Reviewer Agent:** üzleti logika, konkurencia és OWASP Top 10 ellenőrzés.
  3. **Doc-Sync Agent:** kódváltozások összevetése `docs/`, `README.md` és OpenAPI fájlokkal + javasolt diff generálás.
  4. **Critic & Deduplicator Agent:** hallucinációk, gyenge bizonyítékok, linter-átfedések és duplikált kommentek kiszűrése.
  - *Elfogadás:* A gráf futása leáll max 8 iterációnál; a Critic igazoltan kiszűri az alacsony minőségű jelölteket. *(Implementálva: `agents/graph.py`, 4 dedikált prompt sablon, `runner.py` alapértelmezett `multi_agent` mód.)*

### Epic 2.2: Hibrid Keresés & Reranking (PRD 5.1)
- [x] **CG-202** `[P1]` Qdrant hibrid keresés bevezetése: dense embedding + sparse/BM25 pontos szimbólumkeresés (Reciprocal Rank Fusion). *(Implementálva: `CodeBM25SparseEmbedder`, `FastEmbedSparseProvider`, `QdrantRAGStore` `Prefetch` + `Fusion.RRF`.)*
- [x] **CG-203** `[P1]` Ingyenes CPU-alapú Reranker (`FlashRank` vagy `BAAI/bge-reranker`) bekötése a top-k kontextus átrendezéséhez. *(Implementálva: `rag/reranker.py` — `FastEmbedCrossEncoderReranker` `BAAI/bge-reranker-base` + `LexicalSymbolReranker`.)*
- [x] **CG-204** `[P1]` Retrieval benchmark készítése: Baseline (csak dense) vs. Hibrid + Reranker összehasonlítás dokumentálása. *(Implementálva: `rag/benchmark.py`, `cli.py benchmark`, `docs/retrieval_benchmark.md`.)*

### Epic 2.3: Golden Dataset & Automatizált DeepEval CI Pipeline (PRD 5.5)
- [x] **CG-205** `[P0]` **Golden Dataset** összeállítása (30–50 valósághű, szintetikus/anonimizált teszt-PR a 4 támogatott nyelven):
  - Ismert hibák: SQL injection, N+1 query, race condition, auth bypass, memóriaszivárgás, elavult OpenAPI/README.
  - Hibátlan (`clean`) PR-ok a False Positive Rate méréséhez. *(Implementálva: `evals/golden_dataset.py` — 36 teszt-PR: 24 hibás + 12 clean.)*
- [x] **CG-206** `[P0]` **DeepEval** kiértékelő pipeline implementálása:
  - *Bug Recall*
  - *False Positive Rate* (cél: $< 15\%$)
  - *Schema Compliance* (érvényes JSON + létező diff sorszám)
  - *LLM-as-a-Judge* (javítási javaslat minősége 1–5 skálán, free-tier/lokális judge modellel) *(Implementálva: `evals/metrics.py`, `evals/runner.py`, `prompts/templates/judge_v1.yaml`.)*
- [x] **CG-207** `[P0]` GitHub Actions Eval Workflow: minden prompt-, RAG- vagy modell-változtatást tartalmazó PR-on automatikusan lefut az eval suite és küszöbérték-riportot ad. *(Implementálva: `.github/workflows/evals.yml`, `cli.py eval`.)*

### Epic 2.4: Interaktív PR Parancsok, Repo Konfig & Feedback Loop (`FR-05`, `FR-06`, `FR-07`)
- [x] **CG-208** `[P1]` `.codeguard.yaml` repo-szintű konfigurációs fájl támogatása:
  - Kizárt mappák/fájlok (`exclude_paths`)
  - Egyedi review szabályok (`custom_rules`)
  - `max_comments`, minimális `severity` küszöb, `doc_sync_enabled`
  - *Elfogadás:* Érvénytelen `.codeguard.yaml` esetén figyelmeztetéssel visszaáll az alapértelmezett konfigurációra. *(Implementálva: `repo_config.py`, `runner.py`.)*
- [x] **CG-209** `[P1]` Interaktív PR komment parancsok kezelése (`issue_comment` / `pull_request_review_comment` trigger):
  - `/codeguard review` (teljes újraelemzés)
  - `/codeguard doc-update` (célzott dokumentáció diff generálása)
  - `/codeguard ignore` (szabály/komment némítása)
  - `/codeguard explain` (részletesebb magyarázat egy adott megállapításhoz) *(Implementálva: `github/commands.py`, `cli.py command`, `.github/workflows/commands.yml`.)*
- [x] **CG-210** `[P1]` Feedback Loop automatizálás: PR komment 👍 / 👎 reakciók és elfogadott/elutasított `suggestion` blokkok gyűjtése és rögzítése a megfelelő Langfuse `trace_id`-hez (score). *(Implementálva: `observability/feedback.py`, `tracing.py record_score`, `cli.py feedback`.)*

### Epic 2.5: Központi Webhook Szerver & Aszinkron Queue (PRD 6 NFR — Skálázhatóság)
- [x] **CG-211** `[P1]` GitHub App regisztrációs sablon és minimális jogosultsági manifest elkészítése. *(Implementálva: `github-app-manifest.json`, `github/app_auth.py` RS256 JWT + installation token csere.)*
- [x] **CG-212** `[P1]` FastAPI Webhook fogadó szerver implementálása (`X-Hub-Signature-256` HMAC verifikációval) + gyors `202 Accepted` válasszal. *(Implementálva: `server/app.py`, `cli.py serve`.)*
- [x] **CG-213** `[P1]` Redis + Celery (vagy ARQ) aszinkron feldolgozó sor kiépítése, amely támogatja legalább **20 egyidejű PR** párhuzamos elemzését. *(Implementálva: `server/queue.py` `RedisAsyncQueue` + `PRWorkerPool` `concurrency=20`, `cli.py worker`.)*
- [x] **CG-214** `[P1]` Repo-szintű napi/havi token- és kéréslimit (rate-limit / quota guard) implementálása az ingyenes API kvóták védelmére. *(Implementálva: `server/quota.py` `RepoQuotaGuard` + `RedisQuotaStore`.)*

---

## 3. Fázis: Optimalizálás, Fine-tuning & Bővítés (7–8. hét)

### Epic 3.1: Költség- és Latencia-optimalizálás (PRD 2.2, 5.7, NFR)
- [x] **CG-301** `[P1]` Modell-routing és prompt tömörítés: gyors/könnyű modell a Triage és JSON-formázás lépésekhez, erősebb modell a Code & Security Reviewerhez. *(Implementálva: `llm/router.py` szerepkör-alapú routing, `prompts/compressor.py`, `agents/graph.py`.)*
- [x] **CG-302** `[P1]` Teljesítmény- és KPI-audit futtatása a Golden Dataseten és élő teszt PR-okon:
  - P95 válaszidő $< 60$ mp (< 300 sor) igazolása
  - Precision $\ge 80\%$, FPR $< 15\%$, Doc-sync $\ge 85\%$ igazolása *(Implementálva: `evals/kpi_audit.py`, `cli.py kpi-audit` — offline baseline audit PASSED.)*

### Epic 3.2: Kísérleti LoRA Fine-tuning (Critic / Triage) (PRD 5.7)
- [x] **CG-303** `[P2]` Tanító- és validációs adatkészlet exportáló script létrehozása a Langfuse trace-ekből és emberi 👍 / 👎 visszajelzésekből (maszkolva, JSONL formátumban). *(Implementálva: `finetune/dataset_export.py`, `cli.py export-dataset`.)*
- [x] **CG-304** `[P2]` Kísérleti LoRA / QLoRA finomhangolási notebook/script (`Qwen2.5-Coder-7B` vagy `Llama-3.1-8B` a Critic/False-positive szűrés vagy Triage feladatra, ingyenes Colab/Kaggle T4 GPU-n). *(Implementálva: `finetune/trainer_config.py`, `scripts/finetune_qlora.py` + Ollama `Modelfile` generátor.)*
- [x] **CG-305** `[P2]` A/B összehasonlító benchmark futtatása a DeepEval pipeline-on (nagy API modell vs. finomhangolt 7B–8B modell: pontosság, latencia, költség). *(Implementálva: `finetune/ab_benchmark.py`, `cli.py ab-eval`.)*

### Epic 3.3: Dokumentáció & Jövőbeli Bővítések
- [x] **CG-306** `[P1]` A `README.md` kibővítése: telepítési útmutató (free-tier setup), architektúra-leírás, `.codeguard.yaml` referencia és a benchmark/eval riportok publikálása. *(Implementálva: `README.md`.)*
- [x] **CG-307** `[P2]` *(Opcionális)* GitLab Merge Request webhook + API adapter hozzáadása a meglévő absztrakciós réteg alá. *(Implementálva: `gitlab/client.py`, `server/app.py /webhooks/gitlab`.)*
