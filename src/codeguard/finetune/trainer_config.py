"""QLoRA fine-tuning configuration and Ollama Modelfile generator (CG-304)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class QLoRAConfig(BaseModel):
    """Hyperparameters tuned for free-tier 15GB T4 GPU (Google Colab / Kaggle)."""

    base_model: str = "Qwen/Qwen2.5-Coder-7B-Instruct"
    task: Literal["critic", "triage"] = "critic"
    output_dir: str = "./artifacts/codeguard-critic-qlora"
    lora_r: int = Field(default=16, ge=4, le=128)
    lora_alpha: int = Field(default=32, ge=8, le=256)
    lora_dropout: float = Field(default=0.05, ge=0.0, le=0.5)
    load_in_4bit: bool = True
    bnb_4bit_quant_type: Literal["nf4", "fp4"] = "nf4"
    max_seq_length: int = Field(default=2048, ge=512, le=8192)
    per_device_train_batch_size: int = Field(default=2, ge=1, le=16)
    gradient_accumulation_steps: int = Field(default=8, ge=1, le=64)
    learning_rate: float = 2e-4
    num_train_epochs: int = Field(default=3, ge=1, le=20)
    target_modules: list[str] = Field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
    )


def generate_ollama_modelfile(
    config: QLoRAConfig,
    *,
    gguf_path: str = "./codeguard-critic-q4_k_m.gguf",
) -> str:
    """Generate a local Ollama Modelfile for zero-cost Critic/Triage inference."""
    system_prompt = (
        "You are CodeGuard Critic Agent. Filter false positives and output valid JSON."
        if config.task == "critic"
        else "You are CodeGuard Triage Agent. Assess PR scope and return valid JSON."
    )
    return (
        f"FROM {gguf_path}\n"
        f"PARAMETER temperature 0.1\n"
        f"PARAMETER num_ctx {config.max_seq_length}\n"
        f'SYSTEM """{system_prompt}"""\n'
    )
