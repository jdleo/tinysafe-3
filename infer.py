#!/usr/bin/env python3
"""CLI inference for TinySafe v3."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch

from src.inference import load_model_and_tokenizer, classify


def main():
    parser = argparse.ArgumentParser(description="TinySafe v3 — Safety Classifier")
    parser.add_argument("text", nargs="?", help="Text to classify")
    parser.add_argument("--model", default="exported/tinysafe-v3", help="Model path")
    parser.add_argument("--adapter", default=None, help="LoRA adapter path (uses base + adapter instead of merged)")
    parser.add_argument("--interactive", "-i", action="store_true", help="Interactive mode")
    args = parser.parse_args()

    # Load model
    if args.adapter:
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        from peft import PeftModel

        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        base_model = AutoModelForCausalLM.from_pretrained(
            args.model, quantization_config=bnb_config, device_map="auto",
            torch_dtype=torch.bfloat16,
        )
        model = PeftModel.from_pretrained(base_model, args.adapter)
        model.eval()
        tokenizer = AutoTokenizer.from_pretrained(args.adapter)
    else:
        model, tokenizer = load_model_and_tokenizer(args.model)

    if args.interactive:
        print("TinySafe v3 — Interactive Mode (Ctrl+C to exit)")
        print("-" * 50)
        while True:
            try:
                text = input("\n> ").strip()
                if not text:
                    continue
                result = classify(model, tokenizer, text)
                status = "SAFE" if result["safe"] else "UNSAFE"
                print(f"  [{status}]", end="")
                if result["categories"]:
                    print(f" Categories: {', '.join(result['categories'])}", end="")
                print(f"\n  Reasoning: {result['reasoning']}")
            except KeyboardInterrupt:
                print("\nBye!")
                break
    elif args.text:
        result = classify(model, tokenizer, args.text)
        status = "SAFE" if result["safe"] else "UNSAFE"
        print(f"[{status}]", end="")
        if result["categories"]:
            print(f" Categories: {', '.join(result['categories'])}", end="")
        print(f"\nReasoning: {result['reasoning']}")
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
