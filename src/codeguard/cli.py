"""CLI entry point for CodeGuard AI."""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
from collections.abc import Sequence
from pathlib import Path

from codeguard import __version__
from codeguard.agents.tools import ToolContext
from codeguard.config import Settings, get_settings
from codeguard.evals.golden_dataset import load_golden_dataset
from codeguard.evals.kpi_audit import format_kpi_audit_markdown, run_kpi_audit
from codeguard.evals.runner import (
    build_agent_predictor,
    format_eval_report_markdown,
    run_eval_suite,
)
from codeguard.finetune.ab_benchmark import format_ab_report_markdown, run_ab_benchmark
from codeguard.finetune.dataset_export import export_training_jsonl
from codeguard.github.client import GitHubClientError
from codeguard.github.commands import handle_pr_command, load_pr_comment_event
from codeguard.llm.router import FreeTierLLMRouter
from codeguard.observability.feedback import collect_pr_feedback
from codeguard.rag.benchmark import format_benchmark_markdown, run_default_benchmark
from codeguard.rag.indexer import RepositoryIndexer, get_git_changed_files
from codeguard.rag.store import QdrantRAGStore
from codeguard.runner import run_pr_review


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="codeguard",
        description="CodeGuard AI — Automated Code Review & Doc-Sync Agent",
    )
    subparsers = parser.add_subparsers(dest="command")

    subparsers.add_parser("version", help="Print CodeGuard version.")
    subparsers.add_parser("doctor", help="Validate runtime settings and readiness.")

    review_parser = subparsers.add_parser("review", help="Run PR diff review pipeline.")
    review_parser.add_argument("--repo", help="GitHub repository in owner/name format.")
    review_parser.add_argument("--pr", type=int, help="Pull Request number.")
    review_parser.add_argument(
        "--event-path",
        default=os.environ.get("GITHUB_EVENT_PATH"),
        help="Path to GitHub Actions event JSON payload.",
    )
    review_parser.add_argument(
        "--diff-file",
        help="Optional local unified diff file (for offline/dry-run testing).",
    )
    review_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Format PR summary/comments without posting to GitHub.",
    )
    review_parser.add_argument(
        "--repo-path",
        default=".",
        help="Local repository root path for context and .codeguard.yaml.",
    )

    index_parser = subparsers.add_parser("index", help="Index codebase and docs into Qdrant.")
    index_parser.add_argument("--repo-path", default=".", help="Path to repository root.")
    index_parser.add_argument(
        "--incremental",
        action="store_true",
        help="Only index files changed between --base-ref and --head-ref.",
    )
    index_parser.add_argument("--base-ref", default="HEAD~1", help="Base git ref for incremental.")
    index_parser.add_argument("--head-ref", default="HEAD", help="Head git ref for incremental.")
    index_parser.add_argument(
        "--local-qdrant",
        help="Optional local directory path for embedded Qdrant storage.",
    )

    search_parser = subparsers.add_parser("search", help="Search indexed code or docs.")
    search_parser.add_argument("query", help="Search query string.")
    search_parser.add_argument(
        "--collection",
        choices=("code", "docs"),
        default="code",
        help="Target Qdrant collection.",
    )
    search_parser.add_argument("--limit", type=int, default=5, help="Maximum results to return.")
    search_parser.add_argument(
        "--mode",
        choices=("hybrid", "dense"),
        default="hybrid",
        help="Retrieval strategy.",
    )
    search_parser.add_argument(
        "--local-qdrant",
        help="Optional local directory path for embedded Qdrant storage.",
    )

    bench_parser = subparsers.add_parser(
        "benchmark", help="Run Baseline vs. Hybrid+Reranker retrieval benchmark."
    )
    bench_parser.add_argument("--top-k", type=int, default=3, help="Top-K cutoff.")

    eval_parser = subparsers.add_parser(
        "eval", help="Run Golden Dataset DeepEval quality gate."
    )
    eval_parser.add_argument("--dataset", help="Optional path to custom Golden Dataset JSON.")
    eval_parser.add_argument(
        "--offline-smoke",
        action="store_true",
        help="Run offline deterministic smoke predictor when no LLM keys are present.",
    )
    eval_parser.add_argument("--min-recall", type=float, default=0.80)
    eval_parser.add_argument("--max-fpr", type=float, default=0.15)

    cmd_parser = subparsers.add_parser(
        "command", help="Handle interactive /codeguard PR comment command."
    )
    cmd_parser.add_argument(
        "--event-path",
        default=os.environ.get("GITHUB_EVENT_PATH"),
        help="Path to GitHub issue_comment or pull_request_review_comment JSON.",
    )
    cmd_parser.add_argument("--dry-run", action="store_true")

    fb_parser = subparsers.add_parser(
        "feedback", help="Collect GitHub PR reactions/suggestions and sync to Langfuse."
    )
    fb_parser.add_argument("--repo", required=True, help="owner/name repository.")
    fb_parser.add_argument("--pr", type=int, required=True, help="Pull Request number.")
    fb_parser.add_argument("--dry-run", action="store_true")

    serve_parser = subparsers.add_parser("serve", help="Start FastAPI GitHub webhook server.")
    serve_parser.add_argument("--host", default="0.0.0.0")
    serve_parser.add_argument("--port", type=int, default=8080)
    serve_parser.add_argument("--redis", action="store_true", help="Use Redis queue & quotas.")

    worker_parser = subparsers.add_parser("worker", help="Start async PR review worker pool.")
    worker_parser.add_argument("--concurrency", type=int, default=20)
    worker_parser.add_argument("--redis", action="store_true", help="Use Redis queue & quotas.")

    subparsers.add_parser("kpi-audit", help="Run PRD KPI audit across the Golden Dataset.")

    export_parser = subparsers.add_parser(
        "export-dataset", help="Export masked JSONL SFT training/validation datasets."
    )
    export_parser.add_argument("--output-dir", default="artifacts/finetune")
    export_parser.add_argument("--task", choices=("critic", "triage"), default="critic")

    subparsers.add_parser(
        "ab-eval", help="Run A/B comparison (Large API vs. Fine-tuned 7B-8B model)."
    )
    return parser


def _emit_warning(message: str) -> None:
    if os.environ.get("GITHUB_ACTIONS", "").lower() == "true":
        print(f"::warning::{message}")
    else:
        print(f"WARNING: {message}")


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CodeGuard CLI and return a process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "version":
        print(f"codeguard-ai {__version__}")
        return 0

    if args.command == "doctor":
        settings = get_settings()
        warnings = settings.check_readiness()
        print(f"CodeGuard AI v{__version__}")
        print(f"Primary LLM: {settings.llm_primary_provider} ({settings.llm_primary_model})")
        print(f"Fallback LLM: {settings.llm_fallback_provider} ({settings.llm_fallback_model})")
        print(f"Qdrant URL: {settings.qdrant_url}")
        if warnings:
            print("Warnings:")
            for warning in warnings:
                print(f"  - {warning}")
        else:
            print("Status: Ready")
        return 0

    if args.command == "review":
        from codeguard.github.publisher import format_inline_comment_body

        settings = get_settings()
        repo_root = Path(args.repo_path) if args.repo_path else None
        result = run_pr_review(
            settings=settings,
            event_path=args.event_path,
            repo=args.repo,
            pr_number=args.pr,
            diff_file=args.diff_file,
            dry_run=args.dry_run,
            tool_context=ToolContext(repo_root=repo_root) if repo_root else None,
        )
        print(
            f"CodeGuard review status={result.status} "
            f"mode={result.review_mode} "
            f"kept_files={result.kept_files} "
            f"excluded_files={result.excluded_files} "
            f"changed_lines={result.total_changed_lines} "
            f"secrets_redacted={result.secrets_redacted} "
            f"pii_redacted={result.pii_redacted} "
            f"injection_attempts={result.injection_attempts} "
            f"trace_id={result.trace_id}"
        )
        if args.dry_run and result.published_review is not None:
            print("\n" + result.published_review.summary_markdown)
            if result.review_result and result.review_result.review_output.findings:
                print("\n--- Inline Findings ---")
                for f in result.review_result.review_output.findings:
                    print(f"\n[{f.file_path}:{f.line_number}]")
                    print(format_inline_comment_body(f))
        if result.warning:
            _emit_warning(result.warning)
        return result.exit_code

    if args.command == "index":
        settings = get_settings()
        if args.local_qdrant:
            settings = Settings(
                **{**settings.model_dump(), "qdrant_local_path": args.local_qdrant}
            )
        store = QdrantRAGStore.from_settings(settings)
        indexer = RepositoryIndexer(store)
        repo_path = Path(args.repo_path)
        if args.incremental:
            changed, deleted = get_git_changed_files(
                repo_path, args.base_ref, args.head_ref
            )
            stats = indexer.index_paths(repo_path, changed, deleted_paths=deleted)
        else:
            stats = indexer.index_repository(repo_path)
        print(
            f"Indexed files={stats.indexed_files} deleted={stats.deleted_files} "
            f"skipped={stats.skipped_files} code_chunks={stats.code_chunks_upserted} "
            f"doc_chunks={stats.doc_chunks_upserted}"
        )
        return 0

    if args.command == "search":
        settings = get_settings()
        if args.local_qdrant:
            settings = Settings(
                **{**settings.model_dump(), "qdrant_local_path": args.local_qdrant}
            )
        store = QdrantRAGStore.from_settings(settings)
        collection = (
            settings.qdrant_code_collection
            if args.collection == "code"
            else settings.qdrant_docs_collection
        )
        results = store.search(
            collection,
            args.query,
            limit=args.limit,
            mode=args.mode,
            use_reranker=settings.reranker_enabled,
        )
        for item in results:
            c = item.chunk
            print(
                f"[{item.score:.3f}] {c.file_path}:{c.start_line}-{c.end_line} "
                f"({c.kind} {c.symbol_name})"
            )
        return 0

    if args.command == "benchmark":
        report = run_default_benchmark(k=args.top_k)
        print(format_benchmark_markdown(report))
        return 0

    if args.command == "eval":
        settings = get_settings()
        cases = load_golden_dataset(args.dataset)
        router = FreeTierLLMRouter.from_settings(settings)
        predictor = (
            build_agent_predictor(settings=settings, llm_router=router)
            if (not args.offline_smoke and router.has_routes())
            else None
        )
        judge_router = None if args.offline_smoke else (router if router.has_routes() else None)
        eval_report = run_eval_suite(
            cases=cases,
            predictor=predictor,
            judge_router=judge_router,
            min_bug_recall=args.min_recall,
            max_false_positive_rate=args.max_fpr,
        )
        print(format_eval_report_markdown(eval_report))
        return 0 if eval_report.passed_thresholds else 1

    if args.command == "command":
        settings = get_settings()
        try:
            parsed_cmd = load_pr_comment_event(args.event_path) if args.event_path else None
            if parsed_cmd is None:
                print("No /codeguard command found in comment event.")
                return 0
            cmd_res = handle_pr_command(cmd=parsed_cmd, settings=settings, dry_run=args.dry_run)
            print(f"Handled /codeguard {cmd_res.command} (posted={cmd_res.reply_posted})")
            return 0
        except (GitHubClientError, Exception) as exc:
            _emit_warning(f"CodeGuard command failed (fail-open): {exc}")
            return 0 if settings.fail_open else 1

    if args.command == "feedback":
        settings = get_settings()
        fb_report = collect_pr_feedback(
            settings=settings,
            repo=args.repo,
            pr_number=args.pr,
            dry_run=args.dry_run,
        )
        print(
            f"Feedback collected={len(fb_report.items)} "
            f"scores_sent={fb_report.scores_sent}"
        )
        return 0

    if args.command == "serve":
        import uvicorn

        from codeguard.server.app import create_app

        settings = get_settings()
        app = create_app(settings=settings, use_redis=args.redis)
        uvicorn.run(app, host=args.host, port=args.port)
        return 0

    if args.command == "worker":
        from codeguard.server.queue import InMemoryAsyncQueue, PRWorkerPool, RedisAsyncQueue
        from codeguard.server.quota import RepoQuotaGuard

        settings = get_settings()
        queue = RedisAsyncQueue(settings.redis_url) if args.redis else InMemoryAsyncQueue()
        quota = RepoQuotaGuard.from_settings(settings, use_redis=args.redis)
        pool = PRWorkerPool(
            queue=queue,
            settings=settings,
            quota_guard=quota,
            concurrency=args.concurrency,
        )
        asyncio.run(pool.run_forever())
        return 0

    if args.command == "kpi-audit":
        kpi_report = run_kpi_audit()
        print(format_kpi_audit_markdown(kpi_report))
        return 0 if kpi_report.passed_all_kpis else 1

    if args.command == "export-dataset":
        settings = get_settings()
        export_stats = export_training_jsonl(
            output_dir=args.output_dir,
            settings=settings,
            task=args.task,
        )
        print(
            f"Exported {export_stats.exported_examples} examples "
            f"(train={export_stats.train_count}, val={export_stats.val_count}, "
            f"secrets_redacted={export_stats.secrets_redacted}) -> {export_stats.train_path}"
        )
        return 0

    if args.command == "ab-eval":
        ab_report = run_ab_benchmark()
        print(format_ab_report_markdown(ab_report))
        return 0 if ab_report.passed_parity_gate else 1

    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
