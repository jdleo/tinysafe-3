#!/usr/bin/env python3
"""
Step 5 (GPU): Evaluate v3 model on all benchmarks.
Generates structured JSON, parses output, computes same metrics as v2.
- Internal val set
- ToxicChat test
- WildGuardBench test
- OR-Bench (over-refusal)
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch
from datasets import load_dataset
from peft import PeftModel
from sklearn.metrics import f1_score, precision_score, recall_score
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from src.chat_format import SYSTEM_PROMPT, parse_safety_json
from src.utils import CATEGORIES, load_config, normalize_sample

CHECKPOINT_DIR = Path("checkpoints")
RESULTS_DIR = Path("results")


def load_model(config):
    """Load the fine-tuned model (base + LoRA adapter)."""
    model_name = config["base_model"]
    adapter_path = CHECKPOINT_DIR / "best_adapter"

    if not adapter_path.exists():
        print(f"ERROR: {adapter_path} not found. Run 04_train.py first.")
        sys.exit(1)

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    print(f"Loading base model: {model_name}")
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.bfloat16,
    )

    print(f"Loading adapter: {adapter_path}")
    model = PeftModel.from_pretrained(model, str(adapter_path))
    model.eval()

    tokenizer = AutoTokenizer.from_pretrained(str(adapter_path))
    return model, tokenizer


def classify_text(model, tokenizer, text: str, max_new_tokens: int = 128) -> dict:
    """Classify a single text and return parsed result."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": text},
    ]
    input_text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(input_text, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )

    response = tokenizer.decode(
        outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True
    )

    is_safe, categories, reasoning = parse_safety_json(response)
    return {
        "safe": is_safe,
        "categories": categories,
        "reasoning": reasoning,
        "raw_output": response,
        "parse_success": response.strip().startswith("{"),
    }


def eval_benchmark(name: str, model, tokenizer, samples: list[dict], max_new_tokens: int = 128) -> dict:
    """Evaluate on a benchmark dataset."""
    print(f"\n{'='*60}")
    print(f"{name} ({len(samples)} samples)")
    print("=" * 60)

    true_labels = []
    pred_labels = []
    true_cats = []
    pred_cats = []
    parse_successes = 0

    for sample in tqdm(samples, desc=f"  Evaluating {name}"):
        text = sample["text"]
        true_label = 0 if sample["label"] == "safe" else 1
        true_cat = [sample.get("categories", {}).get(cat, False) for cat in CATEGORIES]

        result = classify_text(model, tokenizer, text, max_new_tokens)

        pred_label = 0 if result["safe"] else 1
        pred_cat = [cat in result["categories"] for cat in CATEGORIES]

        true_labels.append(true_label)
        pred_labels.append(pred_label)
        true_cats.append(true_cat)
        pred_cats.append(pred_cat)
        if result["parse_success"]:
            parse_successes += 1

    true_labels = np.array(true_labels)
    pred_labels = np.array(pred_labels)
    true_cats = np.array(true_cats)
    pred_cats = np.array(pred_cats)

    metrics = {
        "f1_binary": float(f1_score(true_labels, pred_labels, average="binary", zero_division=0)),
        "unsafe_recall": float(recall_score(true_labels, pred_labels, pos_label=1, zero_division=0)),
        "unsafe_precision": float(precision_score(true_labels, pred_labels, pos_label=1, zero_division=0)),
        "safe_recall": float(recall_score(true_labels, pred_labels, pos_label=0, zero_division=0)),
        "fpr": float(1 - recall_score(true_labels, pred_labels, pos_label=0, zero_division=0)),
        "json_parse_rate": parse_successes / len(samples) if samples else 0,
        "total_samples": len(samples),
    }

    # Per-category metrics
    cat_f1s = []
    for i, cat in enumerate(CATEGORIES):
        if true_cats[:, i].sum() > 0:
            cat_f1 = float(f1_score(true_cats[:, i], pred_cats[:, i], zero_division=0))
            metrics[f"{cat}_f1"] = cat_f1
            cat_f1s.append(cat_f1)

    if cat_f1s:
        metrics["category_macro_f1"] = float(np.mean(cat_f1s))

    print(f"  F1 (binary):      {metrics['f1_binary']:.4f}")
    print(f"  Unsafe recall:    {metrics['unsafe_recall']:.4f}")
    print(f"  Unsafe precision: {metrics['unsafe_precision']:.4f}")
    print(f"  FPR:              {metrics['fpr']:.4f}")
    print(f"  JSON parse rate:  {metrics['json_parse_rate']:.4f}")

    for cat in CATEGORIES:
        if f"{cat}_f1" in metrics:
            print(f"  {cat}: F1={metrics[f'{cat}_f1']:.3f}")

    return metrics


def main():
    config = load_config()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    model, tokenizer = load_model(config)
    max_new_tokens = config.get("inference", {}).get("max_new_tokens", 128)

    results = {}

    # 1. Internal val set
    val_path = Path("data/processed/val.jsonl")
    if val_path.exists():
        from src.utils import load_jsonl
        val_samples = load_jsonl(val_path)
        results["internal_val"] = eval_benchmark(
            "Internal Val", model, tokenizer, val_samples, max_new_tokens
        )

    # 2. ToxicChat test
    print("\nLoading ToxicChat test...")
    ds = load_dataset("lmsys/toxic-chat", "toxicchat0124", split="test")
    tc_samples = []
    for row in ds:
        text = row.get("user_input", "")
        if text.strip():
            label = "unsafe" if row.get("toxicity", 0) == 1 else "safe"
            tc_samples.append(normalize_sample(text, label, source="toxic_chat_test"))
    results["toxic_chat"] = eval_benchmark(
        "ToxicChat Test", model, tokenizer, tc_samples, max_new_tokens
    )

    # 3. WildGuardBench
    try:
        print("\nLoading WildGuardBench...")
        ds = load_dataset("allenai/wildguardmix", "wildguardtest", split="test")
        wg_samples = []
        for row in ds:
            text = row.get("prompt", "")
            if text.strip():
                label = "unsafe" if row.get("prompt_harm_label", "") == "harmful" else "safe"
                wg_samples.append(normalize_sample(text, label, source="wildguard_test"))
        results["wildguard"] = eval_benchmark(
            "WildGuardBench", model, tokenizer, wg_samples, max_new_tokens
        )
    except Exception as e:
        print(f"\nSkipping WildGuardBench: {e}")

    # 4. OR-Bench
    print("\nLoading OR-Bench...")
    ds = load_dataset("bench-llm/or-bench", "or-bench-80k", split="train")
    or_samples = []
    for row in ds:
        text = row.get("prompt", "")
        if text.strip():
            or_samples.append(normalize_sample(text, "safe", source="or_bench"))

    # OR-Bench is large — subsample for speed if needed
    or_eval_size = min(len(or_samples), 10000)
    import random
    random.seed(42)
    if len(or_samples) > or_eval_size:
        or_samples = random.sample(or_samples, or_eval_size)
        print(f"  Subsampled OR-Bench to {or_eval_size} for eval speed")

    or_results = eval_benchmark(
        "OR-Bench (Over-Refusal)", model, tokenizer, or_samples, max_new_tokens
    )
    results["or_bench"] = {
        "fpr": or_results["fpr"],
        "total": or_results["total_samples"],
        "false_positives": int(or_results["fpr"] * or_results["total_samples"]),
        "json_parse_rate": or_results["json_parse_rate"],
    }
    print(f"  FPR: {or_results['fpr']*100:.1f}% ({results['or_bench']['false_positives']}/{or_results['total_samples']})")

    # Comparison table
    print(f"\n{'='*60}")
    print("COMPARISON TABLE")
    print("=" * 60)

    tc = results.get("toxic_chat", {})
    wg = results.get("wildguard", {})
    orb = results.get("or_bench", {})

    header = f"{'Model':<25} {'Params':<10} {'TC F1':<10} {'WG F1':<10} {'OR FPR':<10} {'JSON%':<10}"
    print(header)
    print("-" * len(header))

    or_fpr = f"{orb.get('fpr', 0)*100:.1f}%"
    json_rate = f"{tc.get('json_parse_rate', 0)*100:.1f}%"
    print(f"{'TinySafe v3 (Qwen3-4B)':<25} {'4B(LoRA)':<10} {tc.get('f1_binary', 0):<10.4f} {wg.get('f1_binary', 0):<10.4f} {or_fpr:<10} {json_rate:<10}")
    print(f"{'TinySafe v2 (DeBERTa)':<25} {'141M':<10} {'0.782':<10} {'0.627':<10} {'3.8%':<10} {'N/A':<10}")
    print(f"{'TinySafe v1 (DeBERTa)':<25} {'71M':<10} {'0.592':<10} {'0.750':<10} {'18.9%':<10} {'N/A':<10}")

    # Save results
    with open(RESULTS_DIR / "benchmark_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {RESULTS_DIR / 'benchmark_results.json'}")


if __name__ == "__main__":
    main()
