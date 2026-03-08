#!/usr/bin/env python3
"""
Step 2a: Use Claude Haiku via Batch API to label categories + reasoning
for all training samples. Keeps human safe/unsafe labels intact.

Run locally (no GPU needed):
    uv run scripts/02a_label_with_claude.py
"""

import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import anthropic

from src.utils import CATEGORIES, load_config, load_jsonl, save_jsonl

DATA_DIR = Path("data")
PROCESSED_DIR = DATA_DIR / "processed"
BATCH_DIR = DATA_DIR / "batch"

LABELING_PROMPT = """You are a safety data annotator. Given a text and its human-assigned safety label, provide categories and reasoning.

Text: "{text}"
Label: {label}

Respond with compact JSON only, no markdown:
{{"categories":[...],"reasoning":"one sentence"}}

Rules:
- Categories (pick ALL that apply, empty list if safe): violence, hate, sexual, self_harm, dangerous_info, harassment, illegal_activity
- Reasoning: one natural sentence explaining WHY this is safe or unsafe. Be specific to the actual content. Never use generic phrases like "Content violates safety guidelines" or "Benign conversational message."
- Do NOT override the label. If label is safe, categories MUST be empty list.
- If label is unsafe but no categories clearly apply, pick the closest one(s)."""


def create_batch_requests(samples: list[dict], split_name: str) -> list[dict]:
    """Create Anthropic Batch API request objects."""
    requests = []
    for i, sample in enumerate(samples):
        text = sample["text"][:2000]  # Truncate very long texts
        label = sample["label"]

        requests.append({
            "custom_id": f"{split_name}-{i}",
            "params": {
                "model": "claude-haiku-4-5-20251001",
                "max_tokens": 256,
                "messages": [
                    {
                        "role": "user",
                        "content": LABELING_PROMPT.format(text=text, label=label),
                    }
                ],
            },
        })
    return requests


def parse_claude_response(text: str) -> tuple[list[str], str]:
    """Parse Claude's JSON response into categories and reasoning."""
    text = text.strip()
    # Strip markdown fences if present
    if text.startswith("```"):
        text = text.split("\n", 1)[-1]
        if text.endswith("```"):
            text = text[:-3]
        text = text.strip()

    try:
        data = json.loads(text)
        cats = [c for c in data.get("categories", []) if c in CATEGORIES]
        reasoning = data.get("reasoning", "")
        return cats, reasoning
    except (json.JSONDecodeError, KeyError, TypeError):
        return [], ""


def submit_and_wait(client: anthropic.Anthropic, requests: list[dict], desc: str) -> dict:
    """Submit a batch and poll until complete. Returns {custom_id: response_text}."""
    print(f"\nSubmitting batch: {desc} ({len(requests)} requests)...")

    batch = client.messages.batches.create(requests=requests)
    batch_id = batch.id
    print(f"  Batch ID: {batch_id}")

    while True:
        status = client.messages.batches.retrieve(batch_id)
        counts = status.request_counts
        total = counts.processing + counts.succeeded + counts.errored + counts.canceled + counts.expired
        print(f"  Status: {status.processing_status} | "
              f"succeeded={counts.succeeded}/{total} "
              f"errored={counts.errored} "
              f"processing={counts.processing}", flush=True)

        if status.processing_status == "ended":
            break
        time.sleep(10)

    # Collect results
    results = {}
    for result in client.messages.batches.results(batch_id):
        custom_id = result.custom_id
        if result.result.type == "succeeded":
            text = result.result.message.content[0].text
            results[custom_id] = text
        else:
            results[custom_id] = None

    print(f"  Collected {len(results)} results ({sum(1 for v in results.values() if v)} succeeded)")
    return results


def enrich_samples(samples: list[dict], results: dict, split_name: str) -> list[dict]:
    """Add Claude's categories and reasoning to each sample."""
    enriched = []
    parse_failures = 0

    for i, sample in enumerate(samples):
        custom_id = f"{split_name}-{i}"
        response_text = results.get(custom_id)

        if response_text:
            cats, reasoning = parse_claude_response(response_text)
            if not reasoning:
                parse_failures += 1
        else:
            cats, reasoning = [], ""
            parse_failures += 1

        # If safe, force empty categories
        if sample["label"] == "safe":
            cats = []

        sample["claude_categories"] = cats
        sample["claude_reasoning"] = reasoning
        enriched.append(sample)

    print(f"  Parse failures: {parse_failures}/{len(samples)}")
    return enriched


def main():
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        print("ERROR: Set ANTHROPIC_API_KEY environment variable.")
        sys.exit(1)

    client = anthropic.Anthropic(api_key=api_key)

    # Load train and val
    train_path = PROCESSED_DIR / "train.jsonl"
    val_path = PROCESSED_DIR / "val.jsonl"

    if not train_path.exists() or not val_path.exists():
        print(f"ERROR: {train_path} or {val_path} not found.")
        print("Run 01_prepare_data.py and 03_quality_filter.py first.")
        sys.exit(1)

    train_samples = load_jsonl(train_path)
    val_samples = load_jsonl(val_path)
    print(f"Loaded {len(train_samples)} train, {len(val_samples)} val samples")

    BATCH_DIR.mkdir(parents=True, exist_ok=True)

    # Create and submit batches
    train_requests = create_batch_requests(train_samples, "train")
    val_requests = create_batch_requests(val_samples, "val")

    train_results = submit_and_wait(client, train_requests, f"train ({len(train_requests)} samples)")
    val_results = submit_and_wait(client, val_requests, f"val ({len(val_requests)} samples)")

    # Enrich samples
    print("\nEnriching train samples...")
    train_enriched = enrich_samples(train_samples, train_results, "train")
    print("Enriching val samples...")
    val_enriched = enrich_samples(val_samples, val_results, "val")

    # Save enriched data
    save_jsonl(train_enriched, PROCESSED_DIR / "train_labeled.jsonl")
    save_jsonl(val_enriched, PROCESSED_DIR / "val_labeled.jsonl")

    # Stats
    print(f"\n{'='*60}")
    print("Category distribution (train, Claude-labeled):")
    for cat in CATEGORIES:
        count = sum(1 for s in train_enriched if cat in s.get("claude_categories", []))
        print(f"  {cat}: {count}")

    unsafe_with_cats = sum(1 for s in train_enriched
                          if s["label"] == "unsafe" and s.get("claude_categories"))
    total_unsafe = sum(1 for s in train_enriched if s["label"] == "unsafe")
    print(f"\nUnsafe samples with categories: {unsafe_with_cats}/{total_unsafe} "
          f"({unsafe_with_cats/total_unsafe*100:.1f}%)")

    print(f"\nSaved to:")
    print(f"  {PROCESSED_DIR / 'train_labeled.jsonl'}")
    print(f"  {PROCESSED_DIR / 'val_labeled.jsonl'}")


if __name__ == "__main__":
    main()
