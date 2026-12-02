"""Experimental LoRA/QLoRA fine-tuning pipeline and A/B benchmarking."""

from codeguard.finetune.ab_benchmark import (
    ABBenchmarkReport,
    ABVariantMetrics,
    format_ab_report_markdown,
    run_ab_benchmark,
)
from codeguard.finetune.dataset_export import (
    DatasetExportStats,
    FineTuneTask,
    TrainingExample,
    TrainingMessage,
    bootstrap_examples_from_golden_dataset,
    build_examples_from_traces,
    export_training_jsonl,
)
from codeguard.finetune.trainer_config import QLoRAConfig, generate_ollama_modelfile

__all__ = [
    "ABBenchmarkReport",
    "ABVariantMetrics",
    "DatasetExportStats",
    "FineTuneTask",
    "QLoRAConfig",
    "TrainingExample",
    "TrainingMessage",
    "bootstrap_examples_from_golden_dataset",
    "build_examples_from_traces",
    "export_training_jsonl",
    "format_ab_report_markdown",
    "generate_ollama_modelfile",
    "run_ab_benchmark",
]
