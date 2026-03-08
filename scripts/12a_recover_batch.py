#!/usr/bin/env python3
"""
Recovery script: Parse downloaded batch results and apply to relabeled data.
Picks up where 12_relabel_with_constitution.py crashed.

Usage:
    uv run scripts/12a_recover_batch.py ~/Downloads/msgbatch_01HuQnHYzgbVkJkSDdUPo7No_results.jsonl
"""

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils import CATEGORIES, load_jsonl, save_jsonl

DATA_DIR = Path("data")
RAW_DIR = DATA_DIR / "raw"
RELABELED_DIR = DATA_DIR / "relabeled_v33"


def parse_response(text):
    """Parse Claude's JSON response."""
    if not text:
        return True, [], ""
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[-1]
        if text.endswith("```"):
            text = text[:-3]
        text = text.strip()
    try:
        data = json.loads(text)
        is_safe = bool(data.get("safe", True))
        cats = [c for c in data.get("categories", []) if c in CATEGORIES]
        reasoning = data.get("reasoning", "")
        return is_safe, cats, reasoning
    except (json.JSONDecodeError, KeyError, TypeError):
        if '"safe":false' in text or '"safe": false' in text:
            return False, [], ""
        return True, [], ""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("batch_file", help="Path to downloaded batch results JSONL")
    parser.add_argument("--wildguard-max", type=int, default=4000)
    parser.add_argument("--relabel-tc", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    RELABELED_DIR.mkdir(parents=True, exist_ok=True)

    # Load batch results
    print(f"Loading batch results from {args.batch_file}...")
    results = {}
    empty_content = 0
    with open(args.batch_file) as f:
        for line in f:
            if not line.strip():
                continue
            entry = json.loads(line)
            cid = entry["custom_id"]
            if entry["result"]["type"] == "succeeded" and entry["result"]["message"]["content"]:
                results[cid] = entry["result"]["message"]["content"][0]["text"]
            else:
                results[cid] = None
                empty_content += 1

    print(f"  Loaded {len(results)} results ({empty_content} empty)")

    # Load raw sources (same logic as script 12)
    tc_samples = load_jsonl(RAW_DIR / "toxicchat_train.jsonl") if (RAW_DIR / "toxicchat_train.jsonl").exists() else []
    wg_samples = load_jsonl(RAW_DIR / "wildguard_train.jsonl") if (RAW_DIR / "wildguard_train.jsonl").exists() else []
    hn_samples = load_jsonl(RAW_DIR / "hard_negatives.jsonl") if (RAW_DIR / "hard_negatives.jsonl").exists() else []

    print(f"  TC={len(tc_samples)}, WG={len(wg_samples)}, HN={len(hn_samples)}")

    # Subsample WildGuard (same seed/logic as script 12)
    if len(wg_samples) > args.wildguard_max:
        wg_safe = [s for s in wg_samples if s["label"] == "safe"]
        wg_unsafe = [s for s in wg_samples if s["label"] == "unsafe"]
        ratio = len(wg_safe) / len(wg_samples)
        n_safe = int(args.wildguard_max * ratio)
        n_unsafe = args.wildguard_max - n_safe
        random.shuffle(wg_safe)
        random.shuffle(wg_unsafe)
        wg_samples = wg_safe[:n_safe] + wg_unsafe[:n_unsafe]
        print(f"  WG subsampled to {len(wg_samples)} (safe={n_safe}, unsafe={n_unsafe})")

    # Verify custom_id ranges match
    tc_ids = sum(1 for k in results if k.startswith("tc-"))
    wg_ids = sum(1 for k in results if k.startswith("wg-"))
    hn_ids = sum(1 for k in results if k.startswith("hn-"))
    print(f"  Batch IDs: tc={tc_ids}, wg={wg_ids}, hn={hn_ids}")

    tc_mode = "full" if args.relabel_tc else "reasoning_only"

    # Apply results
    def apply(samples, prefix, mode):
        labeled = []
        parse_failures = 0
        label_overrides = 0

        for i, s in enumerate(samples):
            raw = results.get(f"{prefix}-{i}")
            is_safe, cats, reasoning = parse_response(raw)

            if raw is None:
                parse_failures += 1

            new_sample = dict(s)
            new_sample["teacher_reasoning"] = reasoning
            new_sample["teacher_categories"] = cats
            new_sample["teacher_raw"] = raw or ""

            if mode == "full":
                teacher_label = "safe" if is_safe else "unsafe"
                if teacher_label != s["label"]:
                    label_overrides += 1
                new_sample["original_label"] = s["label"]
                new_sample["label"] = teacher_label
                new_sample["categories"] = {cat: (cat in cats) for cat in CATEGORIES}
            else:
                if s["label"] == "safe":
                    cats = []
                new_sample["categories"] = {cat: (cat in cats) for cat in CATEGORIES}

            labeled.append(new_sample)

        print(f"  {prefix}: parse_failures={parse_failures}/{len(samples)}", end="")
        if mode == "full":
            print(f", label_overrides={label_overrides}/{len(samples)}")
        else:
            print()
        return labeled

    print("\nApplying teacher labels...")
    tc_labeled = apply(tc_samples, "tc", tc_mode)
    wg_labeled = apply(wg_samples, "wg", "full")
    hn_labeled = apply(hn_samples, "hn", "full")

    # Save
    save_jsonl(tc_labeled, RELABELED_DIR / "toxicchat_train.jsonl")
    save_jsonl(wg_labeled, RELABELED_DIR / "wildguard_train.jsonl")
    save_jsonl(hn_labeled, RELABELED_DIR / "hard_negatives.jsonl")

    # Stats
    print(f"\n{'='*60}")
    print("Relabeling complete!")
    for name, data in [("ToxicChat", tc_labeled), ("WildGuard", wg_labeled), ("HardNegs", hn_labeled)]:
        safe = sum(1 for s in data if s["label"] == "safe")
        unsafe = len(data) - safe
        has_reasoning = sum(1 for s in data if s.get("teacher_reasoning"))
        print(f"\n  {name}: {len(data)} total (safe={safe}, unsafe={unsafe})")
        print(f"    With reasoning: {has_reasoning}/{len(data)}")
        if name == "WildGuard":
            overrides = sum(1 for s in data if s.get("original_label") and s["original_label"] != s["label"])
            print(f"    Label overrides: {overrides}")

    print(f"\nSaved to {RELABELED_DIR}/")


if __name__ == "__main__":
    main()
