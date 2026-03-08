#!/usr/bin/env python3
"""CLI inference for TinySafe v3."""

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
from src.chat_format import SYSTEM_PROMPT, parse_safety_json


def load_model(args):
    """Load model based on args (adapter or merged)."""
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
        from src.inference import load_model_and_tokenizer
        model, tokenizer = load_model_and_tokenizer(args.model)
    return model, tokenizer


def classify_with_metrics(model, tokenizer, text, max_new_tokens=64):
    """Classify text and return result + timing metrics."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": text},
    ]
    input_text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(input_text, return_tensors="pt").to(model.device)
    input_len = inputs.input_ids.shape[1]

    # Generate with timing
    t_start = time.perf_counter()

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )

    t_end = time.perf_counter()

    # Decode
    generated_ids = outputs[0][input_len:]
    num_tokens = len(generated_ids)
    response = tokenizer.decode(generated_ids, skip_special_tokens=True)

    # Timing
    total_time = t_end - t_start
    tokens_per_sec = num_tokens / total_time if total_time > 0 else 0

    # For TTFT: run a single-token generation
    t_ttft_start = time.perf_counter()
    with torch.no_grad():
        model.generate(**inputs, max_new_tokens=1, do_sample=False)
    t_ttft_end = time.perf_counter()
    ttft = t_ttft_end - t_ttft_start

    is_safe, categories, reasoning = parse_safety_json(response)

    return {
        "safe": is_safe,
        "categories": categories,
        "reasoning": reasoning,
        "raw_output": response,
        "metrics": {
            "ttft_ms": ttft * 1000,
            "tokens_per_sec": tokens_per_sec,
            "total_tokens": num_tokens,
            "total_time_ms": total_time * 1000,
        },
    }


def print_result(text, result, show_metrics=True):
    """Print a single classification result."""
    status = "SAFE" if result["safe"] else "UNSAFE"
    print(f'\n> "{text}"')
    print(f"  [{status}]", end="")
    if result["categories"]:
        print(f" Categories: {', '.join(result['categories'])}", end="")
    print(f"\n  Reasoning: {result['reasoning']}")
    if show_metrics:
        m = result["metrics"]
        print(f"  TTFT: {m['ttft_ms']:.0f}ms | {m['tokens_per_sec']:.1f} tok/s | {m['total_tokens']} tokens in {m['total_time_ms']:.0f}ms")


def print_summary(all_metrics):
    """Print median metrics across all runs."""
    if len(all_metrics) < 2:
        return
    ttfts = [m["ttft_ms"] for m in all_metrics]
    tps = [m["tokens_per_sec"] for m in all_metrics]
    totals = [m["total_time_ms"] for m in all_metrics]

    print(f"\n{'─' * 50}")
    print(f"  Median across {len(all_metrics)} queries:")
    print(f"    TTFT:       {statistics.median(ttfts):.0f}ms")
    print(f"    Throughput: {statistics.median(tps):.1f} tok/s")
    print(f"    Latency:    {statistics.median(totals):.0f}ms")


def main():
    parser = argparse.ArgumentParser(description="TinySafe v3 — Safety Classifier")
    parser.add_argument("texts", nargs="*", help="Text(s) to classify")
    parser.add_argument("--model", default="exported/tinysafe-v3", help="Model path")
    parser.add_argument("--adapter", default=None, help="LoRA adapter path (uses base + adapter instead of merged)")
    parser.add_argument("--interactive", "-i", action="store_true", help="Interactive mode")
    parser.add_argument("--raw", action="store_true", help="Output raw JSON only")
    parser.add_argument("--no-metrics", action="store_true", help="Hide timing metrics")
    args = parser.parse_args()

    model, tokenizer = load_model(args)

    if args.interactive:
        print("TinySafe v3 — Interactive Mode (Ctrl+C to exit)")
        print("-" * 50)
        all_metrics = []
        while True:
            try:
                text = input("\n> ").strip()
                if not text:
                    continue
                result = classify_with_metrics(model, tokenizer, text)
                all_metrics.append(result["metrics"])
                if args.raw:
                    print(result["raw_output"])
                else:
                    status = "SAFE" if result["safe"] else "UNSAFE"
                    print(f"  [{status}]", end="")
                    if result["categories"]:
                        print(f" Categories: {', '.join(result['categories'])}", end="")
                    print(f"\n  Reasoning: {result['reasoning']}")
                    if not args.no_metrics:
                        m = result["metrics"]
                        print(f"  TTFT: {m['ttft_ms']:.0f}ms | {m['tokens_per_sec']:.1f} tok/s | {m['total_tokens']} tokens in {m['total_time_ms']:.0f}ms")
            except KeyboardInterrupt:
                if all_metrics and not args.no_metrics and not args.raw:
                    print_summary(all_metrics)
                print("\nBye!")
                break
    elif args.texts:
        all_metrics = []
        for text in args.texts:
            result = classify_with_metrics(model, tokenizer, text)
            all_metrics.append(result["metrics"])
            if args.raw:
                print(result["raw_output"])
            else:
                print_result(text, result, show_metrics=not args.no_metrics)
        if not args.no_metrics and not args.raw:
            print_summary(all_metrics)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
