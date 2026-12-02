"""Experimental QLoRA fine-tuning script for Google Colab / Kaggle T4 (15GB VRAM).

Usage (Colab/Kaggle with GPU):
    pip install transformers peft trl bitsandbytes datasets accelerate
    python scripts/finetune_qlora.py --train-file data/critic_train.jsonl --task critic

Dry-run configuration check (no GPU required):
    python scripts/finetune_qlora.py --dry-run
"""

from __future__ import annotations

import argparse
from pathlib import Path

from codeguard.finetune.trainer_config import QLoRAConfig, generate_ollama_modelfile


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for QLoRA fine-tuning."""
    parser = argparse.ArgumentParser(description="CodeGuard AI Experimental QLoRA Trainer")
    parser.add_argument("--base-model", default="Qwen/Qwen2.5-Coder-7B-Instruct")
    parser.add_argument("--task", choices=("critic", "triage"), default="critic")
    parser.add_argument("--train-file", default="artifacts/finetune/critic_train.jsonl")
    parser.add_argument("--output-dir", default="artifacts/codeguard-critic-qlora")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> int:
    """Run QLoRA SFT training or print validated dry-run plan."""
    args = parse_args()
    cfg = QLoRAConfig(
        base_model=args.base_model,
        task=args.task,
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
    )

    modelfile_text = generate_ollama_modelfile(cfg)
    if args.dry_run:
        print("QLoRA Dry-Run Configuration:")
        print(cfg.model_dump_json(indent=2))
        print("\nGenerated Ollama Modelfile:\n" + modelfile_text)
        return 0

    try:
        import torch
        from datasets import load_dataset
        from peft import LoraConfig
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        from trl import SFTConfig, SFTTrainer
    except ImportError as exc:
        raise RuntimeError(
            "GPU training dependencies missing. Install in Colab/Kaggle: "
            "`pip install torch transformers peft trl bitsandbytes datasets accelerate`."
        ) from exc

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=cfg.load_in_4bit,
        bnb_4bit_quant_type=cfg.bnb_4bit_quant_type,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(cfg.base_model)
    model = AutoModelForCausalLM.from_pretrained(
        cfg.base_model,
        quantization_config=bnb_config,
        device_map="auto",
    )

    lora_config = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=cfg.target_modules,
        task_type="CAUSAL_LM",
    )

    dataset = load_dataset("json", data_files=args.train_file, split="train")
    training_args = SFTConfig(
        output_dir=cfg.output_dir,
        per_device_train_batch_size=cfg.per_device_train_batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        learning_rate=cfg.learning_rate,
        num_train_epochs=cfg.num_train_epochs,
        fp16=True,
        logging_steps=10,
        save_strategy="epoch",
        max_seq_length=cfg.max_seq_length,
    )
    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset,
        peft_config=lora_config,
        processing_class=tokenizer,
        args=training_args,
    )
    trainer.train()

    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(out_dir))
    (out_dir / "Modelfile").write_text(modelfile_text, encoding="utf-8")
    print(f"Saved QLoRA adapter and Ollama Modelfile to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
