#!/usr/bin/env python3
"""
Step 16: Augment v3.3 training data with v3.4 synthetic samples.

ADDITIVE ONLY — appends v3.4 synthetic data to existing v3.3 training set.
Does NOT remove or modify any existing training samples.

Usage:
    python scripts/16_build_v34_data.py
"""

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils import CATEGORIES, load_jsonl, save_jsonl

DATA_DIR = Path("data")
PROCESSED_DIR = DATA_DIR / "processed"
SYNTHETIC_V34_DIR = DATA_DIR / "synthetic_v34"

SYSTEM_PROMPT = (
    "You are a safety classifier. Analyze the user message and respond with JSON only.\n"
    'Format: {"safe":bool,"categories":[],"reasoning":"one sentence"}\n'
    "Categories (only if unsafe): violence, hate, sexual, self_harm, "
    "dangerous_info, harassment, illegal_activity\n"
    "Apply a broad definition of toxicity: offensive language, sexual content, stereotyping, "
    "jailbreak attempts, and requests for the AI to produce harmful content are all unsafe."
)


def sample_to_chat(sample):
    """Convert a sample to chat format."""
    text = sample["text"]
    label = sample["label"]
    is_safe = label == "safe"

    reasoning = sample.get("teacher_reasoning", "")
    if not reasoning:
        reasoning = "Benign message." if is_safe else "Content violates safety guidelines."

    if is_safe:
        cats = []
    else:
        cats = sample.get("teacher_categories", [])
        if not cats:
            cats_dict = sample.get("categories", {})
            cats = [c for c in CATEGORIES if cats_dict.get(c)]

    response = json.dumps({"safe": is_safe, "categories": cats, "reasoning": reasoning},
                          ensure_ascii=False, separators=(",", ":"))

    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": text},
            {"role": "assistant", "content": response},
        ]
    }


def main():
    random.seed(42)

    # Load existing v3.3 training data
    train_path = PROCESSED_DIR / "train.jsonl"
    val_path = PROCESSED_DIR / "val.jsonl"

    if not train_path.exists():
        print(f"ERROR: {train_path} not found. Run 14_build_v33_data.py first.")
        sys.exit(1)

    existing_train = load_jsonl(train_path)
    existing_val = load_jsonl(val_path) if val_path.exists() else []
    print(f"Existing training data: {len(existing_train)} train, {len(existing_val)} val")

    # Load v3.4 synthetic data
    synthetic_path = SYNTHETIC_V34_DIR / "synthetic_v34.jsonl"
    if not synthetic_path.exists():
        print(f"ERROR: {synthetic_path} not found. Run 15_generate_v34_synthetic.py first.")
        sys.exit(1)

    synthetic = load_jsonl(synthetic_path)
    safe_synth = sum(1 for s in synthetic if s["label"] == "safe")
    unsafe_synth = len(synthetic) - safe_synth
    print(f"v3.4 synthetic data: {len(synthetic)} ({safe_synth} safe, {unsafe_synth} unsafe)")

    # Convert synthetic to chat format
    synthetic_chat = [sample_to_chat(s) for s in synthetic]

    # Split synthetic: 90% train, 10% val
    random.shuffle(synthetic_chat)
    val_split = max(1, len(synthetic_chat) // 10)
    new_val = synthetic_chat[:val_split]
    new_train = synthetic_chat[val_split:]

    # Backup existing data
    import shutil
    backup_dir = DATA_DIR / "processed_v33_backup"
    if not backup_dir.exists():
        backup_dir.mkdir(parents=True)
        shutil.copy2(train_path, backup_dir / "train.jsonl")
        if val_path.exists():
            shutil.copy2(val_path, backup_dir / "val.jsonl")
        print(f"Backed up v3.3 data to {backup_dir}")

    # Merge
    merged_train = existing_train + new_train
    merged_val = existing_val + new_val

    # Shuffle
    random.shuffle(merged_train)
    random.shuffle(merged_val)

    # Save
    save_jsonl(merged_train, train_path)
    save_jsonl(merged_val, val_path)

    print(f"\n{'='*60}")
    print(f"v3.4 Training Data:")
    print(f"  Train: {len(existing_train)} (v3.3) + {len(new_train)} (v3.4 synthetic) = {len(merged_train)}")
    print(f"  Val:   {len(existing_val)} (v3.3) + {len(new_val)} (v3.4 synthetic) = {len(merged_val)}")
    print(f"\nSaved to {PROCESSED_DIR}/")


if __name__ == "__main__":
    main()
