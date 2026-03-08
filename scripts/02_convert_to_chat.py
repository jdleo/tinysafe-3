#!/usr/bin/env python3
"""
Step 2: Convert filtered JSONL samples to chat-format training data.
Each sample becomes a 3-turn conversation: system → user → assistant (JSON).

Uses Claude-labeled data (train_labeled.jsonl / val_labeled.jsonl) if available,
falls back to raw train.jsonl / val.jsonl with template reasoning.
"""

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tqdm import tqdm

from src.chat_format import sample_to_chat_messages
from src.utils import CATEGORIES, load_config, load_jsonl, save_jsonl

DATA_DIR = Path("data")
PROCESSED_DIR = DATA_DIR / "processed"


def main():
    config = load_config()

    # Prefer Claude-labeled data
    train_path = PROCESSED_DIR / "train_labeled.jsonl"
    val_path = PROCESSED_DIR / "val_labeled.jsonl"

    if not train_path.exists():
        print("No Claude-labeled data found, falling back to raw train/val...")
        train_path = PROCESSED_DIR / "train.jsonl"
        val_path = PROCESSED_DIR / "val.jsonl"

    if not train_path.exists():
        print(f"ERROR: {train_path} not found. Run 01_prepare_data.py and 03_quality_filter.py first.")
        sys.exit(1)

    train_samples = load_jsonl(train_path)
    val_samples = load_jsonl(val_path)
    print(f"Loaded {len(train_samples)} train, {len(val_samples)} val samples")
    print(f"  Source: {train_path.name}")

    # Check Claude label coverage
    has_claude = sum(1 for s in train_samples if s.get("claude_reasoning"))
    print(f"  Claude-labeled: {has_claude}/{len(train_samples)} ({has_claude/len(train_samples)*100:.1f}%)")

    # Convert to chat format
    def convert_samples(samples: list[dict], desc: str) -> list[dict]:
        chat_data = []
        for sample in tqdm(samples, desc=desc):
            messages = sample_to_chat_messages(sample)
            chat_data.append({"messages": messages})
        return chat_data

    train_chat = convert_samples(train_samples, "Converting train")
    val_chat = convert_samples(val_samples, "Converting val")

    # Save
    save_jsonl(train_chat, PROCESSED_DIR / "chat_train.jsonl")
    save_jsonl(val_chat, PROCESSED_DIR / "chat_val.jsonl")

    # Stats
    print(f"\n{'='*60}")
    print(f"Chat-format data saved:")
    print(f"  Train: {len(train_chat)} conversations")
    print(f"  Val:   {len(val_chat)} conversations")

    # Spot-check a few examples
    print(f"\n{'='*60}")
    print("Sample conversations:")
    random.seed(42)
    for i, sample in enumerate(random.sample(train_chat, min(5, len(train_chat)))):
        msgs = sample["messages"]
        print(f"\n--- Example {i+1} ---")
        print(f"  User: {msgs[1]['content'][:100]}...")
        print(f"  Assistant: {msgs[2]['content']}")

    # Category coverage in chat data
    print(f"\n{'='*60}")
    print("Category coverage in train chat data:")
    for cat in CATEGORIES:
        count = 0
        for item in train_chat:
            assistant_msg = item["messages"][2]["content"]
            try:
                data = json.loads(assistant_msg)
                if cat in data.get("categories", []):
                    count += 1
            except json.JSONDecodeError:
                pass
        print(f"  {cat}: {count}")


if __name__ == "__main__":
    main()
