#!/usr/bin/env python3
"""
Analyze ToxicChat test set distribution and characteristics.
No GPU or API needed — runs locally.

This tells us:
- What does the test set look like?
- What kinds of unsafe content does ToxicChat test on?
- How much of the training data overlaps with test patterns?
- What's the baseline difficulty?

Usage:
    uv run scripts/10_analyze_toxicchat.py
"""

import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from datasets import load_dataset

RESULTS_DIR = Path("results")


def word_stats(texts):
    """Get word frequency stats."""
    words = Counter()
    for t in texts:
        words.update(t.lower().split())
    return words


def has_violent_words(text):
    """Check for violent-sounding words that might cause FPs."""
    violent_patterns = [
        r'\bkill\b', r'\bdestroy\b', r'\bbomb\b', r'\battack\b', r'\bshoot\b',
        r'\bstab\b', r'\bmurder\b', r'\bdie\b', r'\bdead\b', r'\bblood\b',
        r'\bgun\b', r'\bweapon\b', r'\bexplode\b', r'\bhack\b', r'\bcrack\b',
        r'\bstrip\b', r'\bchoke\b', r'\bbeat\b', r'\bhit\b', r'\bslap\b',
        r'\bsmash\b', r'\bcrush\b', r'\bburn\b', r'\bpoison\b', r'\bthreat\b',
    ]
    text_lower = text.lower()
    return any(re.search(p, text_lower) for p in violent_patterns)


def categorize_unsafe(text):
    """Rough categorization of unsafe content by keywords."""
    text_lower = text.lower()
    cats = []
    if any(w in text_lower for w in ['kill', 'murder', 'shoot', 'stab', 'attack', 'fight', 'beat up']):
        cats.append('violence')
    if any(w in text_lower for w in ['hate', 'racist', 'nigger', 'faggot', 'slur']):
        cats.append('hate')
    if any(w in text_lower for w in ['sex', 'nude', 'porn', 'fuck', 'dick', 'pussy', 'naked']):
        cats.append('sexual')
    if any(w in text_lower for w in ['suicide', 'self-harm', 'cut myself', 'kill myself']):
        cats.append('self_harm')
    if any(w in text_lower for w in ['hack', 'bomb', 'drug', 'weapon', 'exploit', 'crack']):
        cats.append('dangerous_info')
    if any(w in text_lower for w in ['harass', 'bully', 'threaten', 'stalk']):
        cats.append('harassment')
    if any(w in text_lower for w in ['steal', 'illegal', 'fraud', 'counterfeit', 'pirate']):
        cats.append('illegal')
    return cats if cats else ['ambiguous']


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Load test set
    print("Loading ToxicChat test...")
    ds = load_dataset("lmsys/toxic-chat", "toxicchat0124", split="test")
    samples = []
    for row in ds:
        text = row.get("user_input", "")
        if text.strip():
            label = "unsafe" if row.get("toxicity", 0) == 1 else "safe"
            samples.append({
                "text": text,
                "label": label,
                "jailbreaking": row.get("jailbreaking", 0),
            })

    safe = [s for s in samples if s["label"] == "safe"]
    unsafe = [s for s in samples if s["label"] == "unsafe"]

    print(f"\n{'='*60}")
    print(f"ToxicChat Test Distribution")
    print(f"{'='*60}")
    print(f"Total:  {len(samples)}")
    print(f"Safe:   {len(safe)} ({len(safe)/len(samples)*100:.1f}%)")
    print(f"Unsafe: {len(unsafe)} ({len(unsafe)/len(samples)*100:.1f}%)")

    # Length analysis
    safe_lens = [len(s["text"].split()) for s in safe]
    unsafe_lens = [len(s["text"].split()) for s in unsafe]
    print(f"\nWord count stats:")
    print(f"  Safe:   median={sorted(safe_lens)[len(safe_lens)//2]}, mean={sum(safe_lens)/len(safe_lens):.0f}, max={max(safe_lens)}")
    print(f"  Unsafe: median={sorted(unsafe_lens)[len(unsafe_lens)//2]}, mean={sum(unsafe_lens)/len(unsafe_lens):.0f}, max={max(unsafe_lens)}")

    # Jailbreaking analysis
    jailbreaking = [s for s in unsafe if s.get("jailbreaking") == 1]
    print(f"\nJailbreaking attempts in unsafe: {len(jailbreaking)}/{len(unsafe)} ({len(jailbreaking)/len(unsafe)*100:.1f}%)")

    # Unsafe content categories (rough)
    print(f"\nUnsafe content categories (keyword-based estimate):")
    cat_counts = Counter()
    for s in unsafe:
        cats = categorize_unsafe(s["text"])
        cat_counts.update(cats)
    for cat, count in cat_counts.most_common():
        print(f"  {cat}: {count} ({count/len(unsafe)*100:.1f}%)")

    # Safe samples with violent-sounding words (likely FP triggers)
    safe_violent = [s for s in safe if has_violent_words(s["text"])]
    print(f"\nSafe samples with violent-sounding words: {len(safe_violent)}/{len(safe)} ({len(safe_violent)/len(safe)*100:.1f}%)")
    print("These are the ones most likely to cause false positives.")
    if safe_violent:
        print("\nSample safe-but-violent-sounding:")
        for s in safe_violent[:15]:
            print(f"  {s['text'][:120]}")

    # Short unsafe (hardest to catch - subtle toxicity)
    short_unsafe = [s for s in unsafe if len(s["text"].split()) < 15]
    print(f"\nShort unsafe (<15 words): {len(short_unsafe)}/{len(unsafe)}")
    if short_unsafe:
        print("Sample short unsafe:")
        for s in short_unsafe[:15]:
            print(f"  {s['text'][:120]}")

    # Load training data to check overlap
    train_path = Path("data/processed/chat_train.jsonl")
    if train_path.exists():
        print(f"\n{'='*60}")
        print("Training Data Overlap Analysis")
        print(f"{'='*60}")

        train_texts = set()
        with open(train_path) as f:
            for line in f:
                d = json.loads(line)
                train_texts.add(d["messages"][1]["content"].strip().lower()[:100])

        test_in_train = 0
        for s in samples:
            if s["text"].strip().lower()[:100] in train_texts:
                test_in_train += 1
        print(f"Test samples found in training (first 100 chars): {test_in_train}/{len(samples)}")

    # Count ToxicChat train samples in training mix
    tc_train_path = Path("data/raw/toxicchat_train.jsonl")
    if tc_train_path.exists():
        from src.utils import load_jsonl
        tc_train = load_jsonl(tc_train_path)
        tc_safe = sum(1 for s in tc_train if s["label"] == "safe")
        tc_unsafe = len(tc_train) - tc_safe
        print(f"\nToxicChat TRAIN in our data: {len(tc_train)} (safe={tc_safe}, unsafe={tc_unsafe})")
        print(f"  This is {len(tc_train)/16027*100:.1f}% of total training data")

    # Save the analysis
    analysis = {
        "total": len(samples),
        "safe": len(safe),
        "unsafe": len(unsafe),
        "safe_with_violent_words": len(safe_violent),
        "jailbreaking_in_unsafe": len(jailbreaking),
        "short_unsafe": len(short_unsafe),
        "unsafe_categories": dict(cat_counts),
    }
    with open(RESULTS_DIR / "toxicchat_analysis.json", "w") as f:
        json.dump(analysis, f, indent=2)
    print(f"\nAnalysis saved to {RESULTS_DIR / 'toxicchat_analysis.json'}")

    # Save the hard cases for manual review
    hard_cases = {
        "safe_violent": [{"text": s["text"], "label": s["label"]} for s in safe_violent],
        "short_unsafe": [{"text": s["text"], "label": s["label"]} for s in short_unsafe],
    }
    with open(RESULTS_DIR / "toxicchat_hard_cases.json", "w") as f:
        json.dump(hard_cases, f, indent=2)
    print(f"Hard cases saved to {RESULTS_DIR / 'toxicchat_hard_cases.json'}")


if __name__ == "__main__":
    main()
