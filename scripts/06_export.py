#!/usr/bin/env python3
"""
Step 6: Merge LoRA adapter into base model and export.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.utils import load_config

CHECKPOINT_DIR = Path("checkpoints")
EXPORT_DIR = Path("exported/tinysafe-v3")


def main():
    config = load_config()
    model_name = config["base_model"]
    adapter_path = CHECKPOINT_DIR / "best_adapter"

    if not adapter_path.exists():
        print(f"ERROR: {adapter_path} not found. Run 04_train.py first.")
        sys.exit(1)

    EXPORT_DIR.mkdir(parents=True, exist_ok=True)

    # Load base model in full precision for merging
    print(f"Loading base model: {model_name} (full precision for merge)")
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        device_map="cpu",
    )

    # Load and merge LoRA
    print(f"Loading adapter: {adapter_path}")
    model = PeftModel.from_pretrained(model, str(adapter_path))
    print("Merging LoRA weights...")
    model = model.merge_and_unload()

    # Save merged model
    print(f"Saving merged model to {EXPORT_DIR}")
    model.save_pretrained(str(EXPORT_DIR))

    # Save tokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(adapter_path))
    tokenizer.save_pretrained(str(EXPORT_DIR))

    print(f"\nExported model to {EXPORT_DIR}")
    print("Files:")
    for f in sorted(EXPORT_DIR.iterdir()):
        size_mb = f.stat().st_size / (1024 * 1024)
        print(f"  {f.name}: {size_mb:.1f} MB")


if __name__ == "__main__":
    main()
