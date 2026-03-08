#!/usr/bin/env python3
"""
Step 4 (GPU): QLoRA fine-tuning with TRL SFTTrainer.
Qwen3-4B-Instruct-2507, 4-bit NF4 quantization, LoRA r=16.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

from src.utils import load_config

CHECKPOINT_DIR = Path("checkpoints")


def main():
    config = load_config()
    qlora_config = config["qlora"]
    train_config = config["training"]
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    model_name = config["base_model"]
    print(f"Base model: {model_name}")

    # 1. Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 2. Load model in 4-bit
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    print("Loading model in 4-bit...")
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.bfloat16,
    )
    model = prepare_model_for_kbit_training(model)

    # 3. Apply LoRA
    lora_config = LoraConfig(
        r=qlora_config["r"],
        lora_alpha=qlora_config["lora_alpha"],
        lora_dropout=qlora_config["lora_dropout"],
        target_modules=qlora_config["target_modules"],
        task_type="CAUSAL_LM",
        bias="none",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # 4. Load chat-formatted data
    data_files = {
        "train": "data/processed/chat_train.jsonl",
        "validation": "data/processed/chat_val.jsonl",
    }
    for split, path in data_files.items():
        if not Path(path).exists():
            print(f"ERROR: {path} not found. Run 03_quality_filter.py then 02_convert_to_chat.py first.")
            sys.exit(1)

    dataset = load_dataset("json", data_files=data_files)
    print(f"Train: {len(dataset['train'])}, Val: {len(dataset['validation'])}")

    # 5. Format function for SFTTrainer
    def format_messages(example):
        """Apply chat template to messages."""
        text = tokenizer.apply_chat_template(
            example["messages"], tokenize=False, add_generation_prompt=False
        )
        return {"text": text}

    dataset = dataset.map(format_messages, num_proc=4)

    # 6. Training config
    effective_batch = train_config["batch_size"] * train_config["gradient_accumulation_steps"]
    print(f"Effective batch size: {effective_batch}")

    sft_config = SFTConfig(
        output_dir=str(CHECKPOINT_DIR),
        num_train_epochs=train_config["num_epochs"],
        per_device_train_batch_size=train_config["batch_size"],
        per_device_eval_batch_size=train_config["batch_size"],
        gradient_accumulation_steps=train_config["gradient_accumulation_steps"],
        learning_rate=train_config["learning_rate"],
        weight_decay=train_config["weight_decay"],
        warmup_steps=int(train_config["warmup_ratio"] * (len(dataset["train"]) // (train_config["batch_size"] * train_config["gradient_accumulation_steps"])) * train_config["num_epochs"]),
        max_grad_norm=train_config["max_grad_norm"],
        bf16=train_config["bf16"],
        max_length=config["max_length"],
        logging_steps=10,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        save_total_limit=2,
        report_to="none",
        dataset_text_field="text",
        packing=False,
    )

    # 7. Train
    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        args=sft_config,
    )

    print("\nStarting training...")
    trainer.train()

    # 8. Save best adapter
    best_dir = CHECKPOINT_DIR / "best_adapter"
    trainer.save_model(str(best_dir))
    tokenizer.save_pretrained(str(best_dir))
    print(f"\nBest adapter saved to {best_dir}")

    # Final eval
    metrics = trainer.evaluate()
    print(f"\nFinal eval metrics: {metrics}")


if __name__ == "__main__":
    main()
