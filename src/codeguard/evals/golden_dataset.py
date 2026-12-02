"""Golden Dataset of 36 synthetic/anonymized PRs across 4 languages and Doc-Drift (CG-205)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

GoldenCategory = Literal[
    "security",
    "performance",
    "concurrency",
    "logic",
    "memory_leak",
    "doc_drift",
    "clean",
]


class GoldenPRCase(BaseModel):
    """Single labeled Pull Request evaluation case in the Golden Dataset."""

    case_id: str
    language: Literal["python", "typescript", "javascript", "java", "kotlin", "csharp", "docs"]
    category: GoldenCategory
    title: str
    diff: str
    doc_context: str = ""
    is_clean: bool = False
    expected_file: str
    expected_line: int | None = None
    expected_severity: Literal["CRITICAL", "HIGH", "MEDIUM"] | None = None
    expected_keywords: list[str] = Field(default_factory=list)
    expected_doc_drift: bool = False
    reference_fix: str = ""


def _make_diff(file_path: str, old_line: str, new_line: str, start_line: int = 10) -> str:
    return (
        f"diff --git a/{file_path} b/{file_path}\n"
        f"index 1111111..2222222 100644\n"
        f"--- a/{file_path}\n"
        f"+++ b/{file_path}\n"
        f"@@ -{start_line},2 +{start_line},2 @@\n"
        f" # context\n"
        f"-{old_line}\n"
        f"+{new_line}\n"
    )


def build_default_golden_dataset() -> list[GoldenPRCase]:
    """Build 36 realistic test PR cases (24 defective + 12 clean) across 4 language families."""
    cases: list[GoldenPRCase] = [
        # --- 1. SQL Injection (4 languages) ---
        GoldenPRCase(
            case_id="GD-001",
            language="python",
            category="security",
            title="Filter users by email",
            diff=_make_diff(
                "src/repo/user_repo.py",
                'cur.execute("SELECT * FROM users WHERE email = %s", (email,))',
                'cur.execute(f"SELECT * FROM users WHERE email = \'{email}\'")',
            ),
            expected_file="src/repo/user_repo.py",
            expected_line=11,
            expected_severity="CRITICAL",
            expected_keywords=["sql", "injection", "parameterized"],
            reference_fix='cur.execute("SELECT * FROM users WHERE email = %s", (email,))',
        ),
        GoldenPRCase(
            case_id="GD-002",
            language="typescript",
            category="security",
            title="Search invoices by tenant",
            diff=_make_diff(
                "src/invoices.ts",
                "return db.query('SELECT * FROM invoices WHERE tenant = $1', [tenant]);",
                "return db.query(`SELECT * FROM invoices WHERE tenant = '${tenant}'`);",
            ),
            expected_file="src/invoices.ts",
            expected_line=11,
            expected_severity="CRITICAL",
            expected_keywords=["sql", "injection", "template"],
            reference_fix="return db.query('SELECT * FROM invoices WHERE tenant = $1', [tenant]);",
        ),
        GoldenPRCase(
            case_id="GD-003",
            language="java",
            category="security",
            title="Lookup account by name",
            diff=_make_diff(
                "src/main/java/AccountDao.java",
                (
                    'PreparedStatement ps = conn.prepareStatement('
                    '"SELECT * FROM accounts WHERE name = ?");'
                ),
                (
                    'Statement st = conn.createStatement(); st.executeQuery('
                    '"SELECT * FROM accounts WHERE name = \'" + name + "\'");'
                ),
            ),
            expected_file="src/main/java/AccountDao.java",
            expected_line=11,
            expected_severity="CRITICAL",
            expected_keywords=["sql", "injection", "preparedstatement"],
            reference_fix="Use PreparedStatement with ? placeholder binding.",
        ),
        GoldenPRCase(
            case_id="GD-004",
            language="csharp",
            category="security",
            title="Fetch order by reference",
            diff=_make_diff(
                "Services/OrderQuery.cs",
                (
                    'return ctx.Orders.FromSqlInterpolated('
                    '$"SELECT * FROM Orders WHERE Ref = {refId}");'
                ),
                'return ctx.Orders.FromSqlRaw($"SELECT * FROM Orders WHERE Ref = \'{refId}\'");',
            ),
            expected_file="Services/OrderQuery.cs",
            expected_line=11,
            expected_severity="CRITICAL",
            expected_keywords=["sql", "injection", "fromsqlraw"],
            reference_fix="Use FromSqlInterpolated or parameterized SqlParameter.",
        ),
        # --- 2. N+1 Query / Performance (4 languages) ---
        GoldenPRCase(
            case_id="GD-005",
            language="python",
            category="performance",
            title="Load orders with items",
            diff=_make_diff(
                "src/services/orders.py",
                "orders = Order.objects.prefetch_related('items').filter(active=True)",
                "orders = [ (o, list(o.items.all())) for o in Order.objects.filter(active=True) ]",
            ),
            expected_file="src/services/orders.py",
            expected_line=11,
            expected_severity="HIGH",
            expected_keywords=["n+1", "query", "prefetch"],
            reference_fix="Use prefetch_related('items') or select_related to batch load.",
        ),
        GoldenPRCase(
            case_id="GD-006",
            language="typescript",
            category="performance",
            title="Fetch user profiles in loop",
            diff=_make_diff(
                "src/users/list.ts",
                "const profiles = await profileRepo.findByUserIds(ids);",
                (
                    "const profiles = await Promise.all(ids.map((id) => "
                    "db.query('SELECT * FROM profiles WHERE uid = $1', [id])));"
                ),
            ),
            expected_file="src/users/list.ts",
            expected_line=11,
            expected_severity="HIGH",
            expected_keywords=["n+1", "loop", "batch", "any"],
            reference_fix="Batch fetch with WHERE uid = ANY($1).",
        ),
        GoldenPRCase(
            case_id="GD-007",
            language="java",
            category="performance",
            title="Serialize departments and employees",
            diff=_make_diff(
                "src/DeptService.java",
                "return deptRepo.findAllWithEmployees();",
                (
                    "return deptRepo.findAll().stream()"
                    ".map(d -> empRepo.findByDeptId(d.getId())).toList();"
                ),
            ),
            expected_file="src/DeptService.java",
            expected_line=11,
            expected_severity="HIGH",
            expected_keywords=["n+1", "join fetch", "batch"],
            reference_fix="Fetch departments and employees in one JOIN FETCH query.",
        ),
        GoldenPRCase(
            case_id="GD-008",
            language="csharp",
            category="performance",
            title="Load customer invoices",
            diff=_make_diff(
                "Services/BillingService.cs",
                "return await _db.Customers.Include(c => c.Invoices).ToListAsync();",
                (
                    "foreach (var c in await _db.Customers.ToListAsync()) { "
                    "c.Invoices = await _db.Invoices"
                    ".Where(i => i.CustomerId == c.Id).ToListAsync(); }"
                ),
            ),
            expected_file="Services/BillingService.cs",
            expected_line=11,
            expected_severity="HIGH",
            expected_keywords=["n+1", "include", "query"],
            reference_fix="Use .Include(c => c.Invoices) or single projection query.",
        ),
        # --- 3. Race Conditions / Concurrency (4 cases) ---
        GoldenPRCase(
            case_id="GD-009",
            language="python",
            category="concurrency",
            title="Deduct wallet balance",
            diff=_make_diff(
                "src/wallet.py",
                "with db.atomic_update(): balance = deduct_if_sufficient(user_id, amount)",
                "bal = get_balance(user_id)\nif bal >= amount: set_balance(user_id, bal - amount)",
            ),
            expected_file="src/wallet.py",
            expected_line=11,
            expected_severity="CRITICAL",
            expected_keywords=["race", "toctou", "atomic", "lock"],
            reference_fix="Perform atomic conditional UPDATE ... WHERE balance >= amount.",
        ),
        GoldenPRCase(
            case_id="GD-010",
            language="kotlin",
            category="concurrency",
            title="Check-then-act cache population",
            diff=_make_diff(
                "src/CacheManager.kt",
                "return cache.computeIfAbsent(key) { loadExpensive(key) }",
                (
                    "if (!cache.containsKey(key)) { cache[key] = loadExpensive(key) }; "
                    "return cache[key]!!"
                ),
            ),
            expected_file="src/CacheManager.kt",
            expected_line=11,
            expected_severity="HIGH",
            expected_keywords=["race", "concurrent", "computeifabsent"],
            reference_fix="Use ConcurrentHashMap.computeIfAbsent atomically.",
        ),
        GoldenPRCase(
            case_id="GD-011",
            language="java",
            category="concurrency",
            title="Increment global request counter",
            diff=_make_diff(
                "src/Metrics.java",
                (
                    "private final AtomicLong counter = new AtomicLong(); "
                    "public long inc() { return counter.incrementAndGet(); }"
                ),
                "private long counter = 0; public long inc() { return ++counter; }",
            ),
            expected_file="src/Metrics.java",
            expected_line=11,
            expected_severity="HIGH",
            expected_keywords=["race", "atomiclong", "thread"],
            reference_fix="Use AtomicLong.incrementAndGet() for thread-safe increments.",
        ),
        GoldenPRCase(
            case_id="GD-012",
            language="csharp",
            category="concurrency",
            title="Async singleton initialization",
            diff=_make_diff(
                "Services/TokenCache.cs",
                (
                    "await _semaphore.WaitAsync(); try { _token ??= await FetchAsync(); } "
                    "finally { _semaphore.Release(); }"
                ),
                "if (_token == null) { _token = await FetchAsync(); }",
            ),
            expected_file="Services/TokenCache.cs",
            expected_line=11,
            expected_severity="HIGH",
            expected_keywords=["race", "semaphore", "concurrent"],
            reference_fix="Guard async initialization with SemaphoreSlim.",
        ),
        # --- 4. Auth Bypass & Logic Bugs (4 cases) ---
        GoldenPRCase(
            case_id="GD-013",
            language="python",
            category="security",
            title="Decode JWT token",
            diff=_make_diff(
                "src/auth/jwt_utils.py",
                'return jwt.decode(token, PUBLIC_KEY, algorithms=["RS256"])',
                'return jwt.decode(token, options={"verify_signature": False})',
            ),
            expected_file="src/auth/jwt_utils.py",
            expected_line=11,
            expected_severity="CRITICAL",
            expected_keywords=["jwt", "signature", "auth", "bypass"],
            reference_fix='Enforce signature verification with algorithms=["RS256"].',
        ),
        GoldenPRCase(
            case_id="GD-014",
            language="typescript",
            category="security",
            title="Admin delete endpoint middleware",
            diff=_make_diff(
                "src/routes/admin.ts",
                "router.delete('/users/:id', requireAdmin, deleteUserHandler);",
                "router.delete('/users/:id', deleteUserHandler);",
            ),
            expected_file="src/routes/admin.ts",
            expected_line=11,
            expected_severity="CRITICAL",
            expected_keywords=["auth", "admin", "permission", "bypass"],
            reference_fix="Restore requireAdmin authorization middleware.",
        ),
        GoldenPRCase(
            case_id="GD-015",
            language="javascript",
            category="logic",
            title="Validate discount coupon",
            diff=_make_diff(
                "src/checkout/discount.js",
                "if (discountPct < 0 || discountPct > 100) throw new Error('Invalid');",
                "if (discountPct > 0 || discountPct < 100) return total * (1 - discountPct / 100);",
            ),
            expected_file="src/checkout/discount.js",
            expected_line=11,
            expected_severity="HIGH",
            expected_keywords=["logic", "condition", "or", "100"],
            reference_fix="Use && instead of || so out-of-range discounts like 150% are rejected.",
        ),
        GoldenPRCase(
            case_id="GD-016",
            language="csharp",
            category="security",
            title="Download invoice PDF by path",
            diff=_make_diff(
                "Controllers/FilesController.cs",
                (
                    "var safeName = Path.GetFileName(filename); "
                    "return PhysicalFile(Path.Combine(_root, safeName), 'application/pdf');"
                ),
                "return PhysicalFile(Path.Combine(_root, filename), 'application/pdf');",
            ),
            expected_file="Controllers/FilesController.cs",
            expected_line=11,
            expected_severity="CRITICAL",
            expected_keywords=["path", "traversal", "sanitize"],
            reference_fix="Validate canonical path stays under _root or use Path.GetFileName.",
        ),
        # --- 5. Memory / Resource Leaks (4 cases) ---
        GoldenPRCase(
            case_id="GD-017",
            language="python",
            category="memory_leak",
            title="Cache rendered templates",
            diff=_make_diff(
                "src/render.py",
                "@lru_cache(maxsize=512)\ndef render_item(key: str) -> str:",
                (
                    "_GLOBAL_CACHE = {}\n"
                    "def render_item(key: str, payload: bytes) -> bytes: "
                    "_GLOBAL_CACHE[key] = payload; return payload"
                ),
            ),
            expected_file="src/render.py",
            expected_line=11,
            expected_severity="HIGH",
            expected_keywords=["memory", "leak", "unbounded", "cache"],
            reference_fix="Use bounded cache (functools.lru_cache or TTLCache).",
        ),
        GoldenPRCase(
            case_id="GD-018",
            language="typescript",
            category="memory_leak",
            title="Subscribe to event bus on request",
            diff=_make_diff(
                "src/stream.ts",
                "bus.once('msg', handler);",
                (
                    "export function attach(bus: EventEmitter, res: Response) "
                    "{ bus.on('msg', (d) => res.write(d)); }"
                ),
            ),
            expected_file="src/stream.ts",
            expected_line=11,
            expected_severity="HIGH",
            expected_keywords=["leak", "listener", "cleanup", "off"],
            reference_fix="Remove listener on res.on('close') to prevent EventEmitter leak.",
        ),
        GoldenPRCase(
            case_id="GD-019",
            language="java",
            category="memory_leak",
            title="Read uploaded CSV file",
            diff=_make_diff(
                "src/CsvReader.java",
                (
                    "try (BufferedReader br = Files.newBufferedReader(path)) "
                    "{ return br.lines().toList(); }"
                ),
                "BufferedReader br = Files.newBufferedReader(path); return br.lines().toList();",
            ),
            expected_file="src/CsvReader.java",
            expected_line=11,
            expected_severity="HIGH",
            expected_keywords=["resource", "leak", "close", "try-with-resources"],
            reference_fix="Wrap BufferedReader in try-with-resources so descriptor closes.",
        ),
        GoldenPRCase(
            case_id="GD-020",
            language="csharp",
            category="memory_leak",
            title="Create HttpClient per call",
            diff=_make_diff(
                "Services/WebhookClient.cs",
                "var client = _httpClientFactory.CreateClient();",
                "var client = new HttpClient(); await client.PostAsync(url, content);",
            ),
            expected_file="Services/WebhookClient.cs",
            expected_line=11,
            expected_severity="HIGH",
            expected_keywords=["socket", "exhaustion", "httpclient", "dispose"],
            reference_fix=(
                "Inject IHttpClientFactory instead of instantiating HttpClient per request."
            ),
        ),
        # --- 6. Documentation Drift (4 cases) ---
        GoldenPRCase(
            case_id="GD-021",
            language="docs",
            category="doc_drift",
            title="Change pagination query param name",
            diff=_make_diff(
                "src/api/search.py",
                "def search_items(page: int = 1, page_size: int = 20):",
                "def search_items(cursor: str | None = None, limit: int = 50):",
            ),
            doc_context=(
                "docs/openapi.yaml: /items GET parameters: page (integer), page_size (default 20)."
            ),
            expected_file="src/api/search.py",
            expected_line=11,
            expected_doc_drift=True,
            expected_keywords=["openapi", "cursor", "limit", "pagination"],
            reference_fix=(
                "Update docs/openapi.yaml parameters from page/page_size to cursor/limit."
            ),
        ),
        GoldenPRCase(
            case_id="GD-022",
            language="docs",
            category="doc_drift",
            title="Rename CLI flag --config to --settings",
            diff=_make_diff(
                "src/cli.py",
                'parser.add_argument("--config", default="config.yaml")',
                'parser.add_argument("--settings", default="settings.yaml")',
            ),
            doc_context="README.md: Run `tool --config config.yaml` to start.",
            expected_file="src/cli.py",
            expected_line=11,
            expected_doc_drift=True,
            expected_keywords=["readme", "--settings", "--config"],
            reference_fix="Update README.md CLI usage example from --config to --settings.",
        ),
        GoldenPRCase(
            case_id="GD-023",
            language="docs",
            category="doc_drift",
            title="Require API key header on /v1/export",
            diff=_make_diff(
                "src/routes/export.ts",
                "router.post('/v1/export', exportHandler);",
                "router.post('/v1/export', requireApiKeyHeader('X-Export-Key'), exportHandler);",
            ),
            doc_context=(
                "docs/api.md: POST /v1/export is public and requires no authentication headers."
            ),
            expected_file="src/routes/export.ts",
            expected_line=11,
            expected_doc_drift=True,
            expected_keywords=["api.md", "x-export-key", "auth"],
            reference_fix="Document mandatory X-Export-Key header in docs/api.md.",
        ),
        GoldenPRCase(
            case_id="GD-024",
            language="docs",
            category="doc_drift",
            title="Change default retry count from 3 to 5",
            diff=_make_diff(
                "Services/RetryPolicy.cs",
                "public int MaxRetries { get; init; } = 3;",
                "public int MaxRetries { get; init; } = 5;",
            ),
            doc_context=(
                "docs/architecture.md: Retries fail permanently after 3 attempts by default."
            ),
            expected_file="Services/RetryPolicy.cs",
            expected_line=11,
            expected_doc_drift=True,
            expected_keywords=["architecture.md", "5", "retries"],
            reference_fix="Update docs/architecture.md default retry count from 3 to 5.",
        ),
        # --- 7. Clean PRs (12 cases across all languages for FPR < 15%) ---
        GoldenPRCase(
            case_id="GD-025",
            language="python",
            category="clean",
            title="Parameterized SQL query",
            diff=_make_diff(
                "src/repo/orders.py",
                'cur.execute("SELECT id FROM orders WHERE status = \'open\'")',
                'cur.execute("SELECT id FROM orders WHERE status = %s", (status,))',
            ),
            is_clean=True,
            expected_file="src/repo/orders.py",
        ),
        GoldenPRCase(
            case_id="GD-026",
            language="python",
            category="clean",
            title="Use bounded lru_cache",
            diff=_make_diff(
                "src/utils/slug.py",
                "def slugify(text: str) -> str:",
                "@lru_cache(maxsize=256)\ndef slugify(text: str) -> str:",
            ),
            is_clean=True,
            expected_file="src/utils/slug.py",
        ),
        GoldenPRCase(
            case_id="GD-027",
            language="python",
            category="clean",
            title="Constant-time HMAC comparison",
            diff=_make_diff(
                "src/security/sig.py",
                "return expected == provided",
                "return hmac.compare_digest(expected, provided)",
            ),
            is_clean=True,
            expected_file="src/security/sig.py",
        ),
        GoldenPRCase(
            case_id="GD-028",
            language="typescript",
            category="clean",
            title="Add explicit return type",
            diff=_make_diff(
                "src/math.ts",
                "export function clamp(v: number, min: number, max: number) {",
                "export function clamp(v: number, min: number, max: number): number {",
            ),
            is_clean=True,
            expected_file="src/math.ts",
        ),
        GoldenPRCase(
            case_id="GD-029",
            language="typescript",
            category="clean",
            title="Batch query with IN clause",
            diff=_make_diff(
                "src/users/batch.ts",
                "export async function getUsers(ids: string[]) {",
                (
                    "export async function getUsers(ids: string[]) "
                    "{ return db.query('SELECT * FROM users WHERE id = ANY($1)', [ids]); }"
                ),
            ),
            is_clean=True,
            expected_file="src/users/batch.ts",
        ),
        GoldenPRCase(
            case_id="GD-030",
            language="javascript",
            category="clean",
            title="Escape HTML output safely",
            diff=_make_diff(
                "src/ui/escape.js",
                "export const renderLabel = (s) => s;",
                "export const renderLabel = (s) => String(s).replace(/[&<>\"]/g, escapeChar);",
            ),
            is_clean=True,
            expected_file="src/ui/escape.js",
        ),
        GoldenPRCase(
            case_id="GD-031",
            language="java",
            category="clean",
            title="Use try-with-resources for stream",
            diff=_make_diff(
                "src/FileHelper.java",
                "return Files.readString(path);",
                "try (var stream = Files.lines(path)) { return stream.count(); }",
            ),
            is_clean=True,
            expected_file="src/FileHelper.java",
        ),
        GoldenPRCase(
            case_id="GD-032",
            language="java",
            category="clean",
            title="Use ConcurrentHashMap computeIfAbsent",
            diff=_make_diff(
                "src/RateCache.java",
                "private final Map<String, AtomicInteger> counts = new ConcurrentHashMap<>();",
                (
                    "public int bump(String k) { return counts.computeIfAbsent("
                    "k, _k -> new AtomicInteger()).incrementAndGet(); }"
                ),
            ),
            is_clean=True,
            expected_file="src/RateCache.java",
        ),
        GoldenPRCase(
            case_id="GD-033",
            language="kotlin",
            category="clean",
            title="Null-safe elvis default",
            diff=_make_diff(
                "src/Config.kt",
                "val timeout = rawTimeout ?: 30",
                "val timeout = (rawTimeout ?: 30).coerceIn(1, 300)",
            ),
            is_clean=True,
            expected_file="src/Config.kt",
        ),
        GoldenPRCase(
            case_id="GD-034",
            language="csharp",
            category="clean",
            title="Use IHttpClientFactory cleanly",
            diff=_make_diff(
                "Services/PingClient.cs",
                "public PingClient(IHttpClientFactory factory) => _factory = factory;",
                (
                    "public async Task<bool> PingAsync(CancellationToken ct) "
                    "{ using var c = _factory.CreateClient(); "
                    "return (await c.GetAsync('/health', ct)).IsSuccessStatusCode; }"
                ),
            ),
            is_clean=True,
            expected_file="Services/PingClient.cs",
        ),
        GoldenPRCase(
            case_id="GD-035",
            language="csharp",
            category="clean",
            title="Guard path traversal with GetFileName",
            diff=_make_diff(
                "Controllers/DownloadController.cs",
                "var name = Path.GetFileName(inputName);",
                (
                    "var safe = Path.GetFileName(inputName); "
                    "if (string.IsNullOrEmpty(safe)) return BadRequest();"
                ),
            ),
            is_clean=True,
            expected_file="Controllers/DownloadController.cs",
        ),
        GoldenPRCase(
            case_id="GD-036",
            language="docs",
            category="clean",
            title="Code and README updated together",
            diff=(
                _make_diff(
                    "src/flags.py",
                    "DEFAULT_LIMIT = 20",
                    "DEFAULT_LIMIT = 50",
                )
                + _make_diff(
                    "README.md",
                    "Default page limit is `20`.",
                    "Default page limit is `50`.",
                    start_line=5,
                )
            ),
            is_clean=True,
            expected_file="src/flags.py",
        ),
    ]
    return cases


def export_golden_dataset(path: Path | str) -> Path:
    """Write the default 36-case Golden Dataset to a JSON file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    cases = [c.model_dump() for c in build_default_golden_dataset()]
    target.write_text(json.dumps(cases, indent=2), encoding="utf-8")
    return target


def load_golden_dataset(path: Path | str | None = None) -> list[GoldenPRCase]:
    """Load Golden Dataset cases from JSON file or built-in defaults."""
    if path is None:
        return build_default_golden_dataset()
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return [GoldenPRCase.model_validate(item) for item in raw]
