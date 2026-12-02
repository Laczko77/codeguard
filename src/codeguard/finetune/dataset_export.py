"""Masked JSONL training/validation dataset exporter for LoRA fine-tuning (CG-303)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

import httpx
from pydantic import BaseModel, Field

from codeguard.config import Settings
from codeguard.evals.golden_dataset import build_default_golden_dataset
from codeguard.safety.secrets import redact_secrets_and_pii

FineTuneTask = Literal["critic", "triage"]


class TrainingMessage(BaseModel):
    """Single chat message inside an instruction-tuning JSONL example."""

    role: Literal["system", "user", "assistant"]
    content: str


class TrainingExample(BaseModel):
    """Chat-formatted SFT training example with provenance metadata."""

    messages: list[TrainingMessage]
    metadata: dict[str, Any] = Field(default_factory=dict)


class DatasetExportStats(BaseModel):
    """Summary counters produced by exporting a fine-tuning dataset."""

    total_traces_fetched: int = 0
    exported_examples: int = 0
    train_count: int = 0
    val_count: int = 0
    secrets_redacted: int = 0
    train_path: str
    val_path: str


def _redact_text(text: str) -> tuple[str, int]:
    res = redact_secrets_and_pii(text, use_gitleaks=False)
    return res.sanitized_text, res.secrets_count + res.pii_count


def fetch_langfuse_traces_and_scores(
    *,
    host: str,
    public_key: str,
    secret_key: str,
    limit: int = 100,
    transport: httpx.BaseTransport | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Fetch traces and user-feedback scores from Langfuse Public API."""
    base = host.rstrip("/")
    with httpx.Client(timeout=20.0, auth=(public_key, secret_key), transport=transport) as client:
        traces_resp = client.get(f"{base}/api/public/traces", params={"limit": limit})
        traces_resp.raise_for_status()
        scores_resp = client.get(f"{base}/api/public/scores", params={"limit": limit * 2})
        scores_resp.raise_for_status()

    traces_data = (traces_resp.json() or {}).get("data") or []
    scores_data = (scores_resp.json() or {}).get("data") or []
    return list(traces_data), list(scores_data)


def build_examples_from_traces(
    traces: list[dict[str, Any]],
    scores: list[dict[str, Any]],
    *,
    task: FineTuneTask = "critic",
    min_positive_score: float = 0.8,
) -> tuple[list[TrainingExample], int]:
    """Convert masked Langfuse traces + feedback scores into chat SFT examples."""
    scores_by_trace: dict[str, list[float]] = {}
    for sc in scores:
        tid = sc.get("traceId")
        val = sc.get("value")
        if isinstance(tid, str) and isinstance(val, (int, float)):
            scores_by_trace.setdefault(tid, []).append(float(val))

    examples: list[TrainingExample] = []
    redacted_total = 0

    for tr in traces:
        tid = str(tr.get("id") or "")
        trace_scores = scores_by_trace.get(tid, [])
        if trace_scores:
            avg_score = sum(trace_scores) / len(trace_scores)
            if avg_score < min_positive_score:
                # Reject negatively rated traces from positive SFT imitation set
                continue
        else:
            avg_score = 1.0

        meta = tr.get("metadata") or {}
        raw_input = json.dumps(
            {
                "repo": meta.get("repo", ""),
                "pr_number": meta.get("pr_number", 0),
                "tool_calls": meta.get("tool_calls_executed", []),
                "input": tr.get("input", ""),
            },
            ensure_ascii=False,
        )
        raw_output = str(tr.get("output") or "").strip()
        if not raw_output:
            continue

        clean_input, n_in = _redact_text(raw_input)
        clean_output, n_out = _redact_text(raw_output)
        redacted_total += n_in + n_out

        sys_msg = (
            "You are CodeGuard Critic Agent. Filter false positives and output concise review JSON."
            if task == "critic"
            else "You are CodeGuard Triage Agent. Identify scope, risk areas, and RAG queries."
        )
        examples.append(
            TrainingExample(
                messages=[
                    TrainingMessage(role="system", content=sys_msg),
                    TrainingMessage(role="user", content=clean_input),
                    TrainingMessage(role="assistant", content=clean_output),
                ],
                metadata={
                    "task": task,
                    "trace_id": tid,
                    "feedback_score": round(avg_score, 3),
                },
            )
        )

    return examples, redacted_total


def bootstrap_examples_from_golden_dataset(
    *, task: FineTuneTask = "critic"
) -> list[TrainingExample]:
    """Generate clean baseline SFT examples from the Golden Dataset when traces are scarce."""
    examples: list[TrainingExample] = []
    sys_msg = (
        "You are CodeGuard Critic Agent. Filter false positives and output concise review JSON."
        if task == "critic"
        else "You are CodeGuard Triage Agent. Identify scope, risk areas, and RAG queries."
    )
    for case in build_default_golden_dataset():
        clean_diff, _ = _redact_text(case.diff)
        if task == "triage":
            target = json.dumps(
                {
                    "triage_notes": f"Review {case.expected_file} ({case.category}).",
                    "code_queries": [case.expected_file],
                    "doc_queries": [case.title] if case.expected_doc_drift else [],
                    "files_to_inspect": [case.expected_file],
                }
            )
        else:
            verdict = {
                "keep_findings": not case.is_clean,
                "category": case.category,
                "expected_severity": case.expected_severity or "LOW",
                "reference_fix": case.reference_fix,
            }
            target = json.dumps(verdict)

        examples.append(
            TrainingExample(
                messages=[
                    TrainingMessage(role="system", content=sys_msg),
                    TrainingMessage(
                        role="user",
                        content=f"Title: {case.title}\nDiff:\n{clean_diff}",
                    ),
                    TrainingMessage(role="assistant", content=target),
                ],
                metadata={"task": task, "source": "golden_dataset", "case_id": case.case_id},
            )
        )
    return examples


def export_training_jsonl(
    *,
    output_dir: Path | str,
    settings: Settings | None = None,
    task: FineTuneTask = "critic",
    val_ratio: float = 0.2,
    include_golden_bootstrap: bool = True,
    langfuse_transport: httpx.BaseTransport | None = None,
) -> DatasetExportStats:
    """Fetch Langfuse traces (if configured), mask secrets, split 80/20, and write JSONL."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    train_file = out_path / f"{task}_train.jsonl"
    val_file = out_path / f"{task}_val.jsonl"

    traces_fetched = 0
    examples: list[TrainingExample] = []
    redacted_count = 0

    if (
        settings is not None
        and settings.langfuse_enabled
        and settings.langfuse_public_key is not None
        and settings.langfuse_secret_key is not None
    ):
        traces, scores = fetch_langfuse_traces_and_scores(
            host=settings.langfuse_host,
            public_key=settings.langfuse_public_key.get_secret_value(),
            secret_key=settings.langfuse_secret_key.get_secret_value(),
            transport=langfuse_transport,
        )
        traces_fetched = len(traces)
        examples, redacted_count = build_examples_from_traces(traces, scores, task=task)

    if include_golden_bootstrap:
        examples.extend(bootstrap_examples_from_golden_dataset(task=task))

    split_idx = (
        max(1, int(len(examples) * (1.0 - val_ratio)))
        if len(examples) > 1
        else len(examples)
    )
    train_items = examples[:split_idx]
    val_items = examples[split_idx:]

    train_file.write_text(
        "\n".join(ex.model_dump_json() for ex in train_items) + ("\n" if train_items else ""),
        encoding="utf-8",
    )
    val_file.write_text(
        "\n".join(ex.model_dump_json() for ex in val_items) + ("\n" if val_items else ""),
        encoding="utf-8",
    )

    return DatasetExportStats(
        total_traces_fetched=traces_fetched,
        exported_examples=len(examples),
        train_count=len(train_items),
        val_count=len(val_items),
        secrets_redacted=redacted_count,
        train_path=str(train_file),
        val_path=str(val_file),
    )
