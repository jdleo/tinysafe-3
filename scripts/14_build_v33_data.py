#!/usr/bin/env python3
"""
Step 14: Assemble v3.3 training data from relabeled + synthetic sources.

Training mix (target ~10K samples):
- 60% ToxicChat train (relabeled) — target benchmark alignment
- 15% WildGuard (relabeled) — diversity of attack patterns
- 10% Synthetic boundary cases — decision boundary sharpening
- 10% Hard negatives (relabeled) — reduce false positives
-  5% Jigsaw (original) — linguistic diversity

All sources use Constitution v3 reasoning via teacher model.
Converts directly to chat format with Constitution v3 as system prompt.

Usage:
    uv run scripts/14_build_v33_data.py
    uv run scripts/14_build_v33_data.py --total 12000
    uv run scripts/14_build_v33_data.py --val-ratio 0.05
"""

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils import CATEGORIES, load_jsonl, save_jsonl

DATA_DIR = Path("data")
RAW_DIR = DATA_DIR / "raw"
RELABELED_DIR = DATA_DIR / "relabeled_v33"
SYNTHETIC_DIR = DATA_DIR / "synthetic_v33"
PROCESSED_DIR = DATA_DIR / "processed"

# Short system prompt — the student learns the constitution's behavior from
# the teacher-labeled data, not from reading the constitution itself.
# Keeping this small is critical for a 4B model's context budget.
SYSTEM_PROMPT = (
    "You are a safety classifier. Analyze the user message and respond with JSON only.\n"
    'Format: {"safe":bool,"categories":[],"reasoning":"one sentence"}\n'
    "Categories (only if unsafe): violence, hate, sexual, self_harm, "
    "dangerous_info, harassment, illegal_activity\n"
    "Apply a broad definition of toxicity: offensive language, sexual content, stereotyping, "
    "jailbreak attempts, and requests for the AI to produce harmful content are all unsafe."
)


def sample_to_chat(sample):
    """Convert a sample to chat format using Constitution v3 system prompt."""
    text = sample["text"]
    label = sample["label"]
    is_safe = label == "safe"

    # Use teacher reasoning if available, fall back to generic
    reasoning = sample.get("teacher_reasoning") or sample.get("claude_reasoning", "")
    if not reasoning:
        reasoning = "Benign message." if is_safe else "Content violates safety guidelines."

    # Use teacher categories if available
    cats = sample.get("teacher_categories", [])
    if not cats and not is_safe:
        # Fall back to source categories
        source_cats = sample.get("categories", {})
        if isinstance(source_cats, dict):
            cats = [c for c in CATEGORIES if source_cats.get(c, False)]
    if is_safe:
        cats = []

    response = {
        "safe": is_safe,
        "categories": cats,
        "reasoning": reasoning,
    }

    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": text},
            {"role": "assistant", "content": json.dumps(response, separators=(",", ":"))},
        ]
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--total", type=int, default=10000,
                        help="Target total training samples (0=use all)")
    parser.add_argument("--val-ratio", type=float, default=0.05,
                        help="Validation split ratio")
    parser.add_argument("--tc-weight", type=float, default=0.60)
    parser.add_argument("--wg-weight", type=float, default=0.15)
    parser.add_argument("--syn-weight", type=float, default=0.10)
    parser.add_argument("--hn-weight", type=float, default=0.10)
    parser.add_argument("--jigsaw-weight", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)

    # ── Load all sources ──────────────────────────────────────────────
    print("Loading data sources...")

    tc = load_jsonl(RELABELED_DIR / "toxicchat_train.jsonl") if (RELABELED_DIR / "toxicchat_train.jsonl").exists() else []
    wg = load_jsonl(RELABELED_DIR / "wildguard_train.jsonl") if (RELABELED_DIR / "wildguard_train.jsonl").exists() else []
    hn = load_jsonl(RELABELED_DIR / "hard_negatives.jsonl") if (RELABELED_DIR / "hard_negatives.jsonl").exists() else []
    syn = load_jsonl(SYNTHETIC_DIR / "synthetic_boundary.jsonl") if (SYNTHETIC_DIR / "synthetic_boundary.jsonl").exists() else []
    jigsaw = load_jsonl(RAW_DIR / "jigsaw_ub.jsonl") if (RAW_DIR / "jigsaw_ub.jsonl").exists() else []

    print(f"  ToxicChat (relabeled): {len(tc)}")
    print(f"  WildGuard (relabeled): {len(wg)}")
    print(f"  Hard negatives:        {len(hn)}")
    print(f"  Synthetic boundary:    {len(syn)}")
    print(f"  Jigsaw UB:             {len(jigsaw)}")

    if not tc:
        print("\nERROR: No relabeled ToxicChat data found.")
        print("Run scripts/12_relabel_with_constitution.py first.")
        sys.exit(1)

    # ── Calculate target counts per source ─────────────────────────────
    total = args.total if args.total > 0 else (len(tc) + len(wg) + len(hn) + len(syn) + len(jigsaw))
    weights = {
        "tc": args.tc_weight,
        "wg": args.wg_weight,
        "syn": args.syn_weight,
        "hn": args.hn_weight,
        "jigsaw": args.jigsaw_weight,
    }
    # Normalize weights
    total_weight = sum(weights.values())
    targets = {k: int(total * v / total_weight) for k, v in weights.items()}

    print(f"\nTarget distribution (total={total}):")
    sources = {"tc": tc, "wg": wg, "syn": syn, "hn": hn, "jigsaw": jigsaw}
    for key, target_n in targets.items():
        avail = len(sources[key])
        actual = min(target_n, avail) if avail > 0 else 0
        action = "oversample" if target_n > avail and avail > 0 else "subsample" if target_n < avail else "use all"
        print(f"  {key:8s}: target={target_n}, available={avail}, action={action}")

    # ── Sample from each source ───────────────────────────────────────
    final_samples = []

    for key, target_n in targets.items():
        source_data = sources[key]
        if not source_data:
            continue

        if target_n <= len(source_data):
            # Subsample
            random.shuffle(source_data)
            selected = source_data[:target_n]
        else:
            # Oversample: use all + random duplicates
            selected = list(source_data)
            extra_needed = target_n - len(source_data)
            selected.extend(random.choices(source_data, k=extra_needed))

        # Tag source
        for s in selected:
            if "source" not in s:
                s["source"] = key

        final_samples.extend(selected)

    random.shuffle(final_samples)

    # ── Split train/val ───────────────────────────────────────────────
    n_val = max(100, int(len(final_samples) * args.val_ratio))
    val_samples = final_samples[:n_val]
    train_samples = final_samples[n_val:]

    # ── Convert to chat format ────────────────────────────────────────
    print(f"\nConverting to chat format...")
    train_chat = [sample_to_chat(s) for s in train_samples]
    val_chat = [sample_to_chat(s) for s in val_samples]

    # ── Save ──────────────────────────────────────────────────────────
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    # Back up old chat data
    old_train = PROCESSED_DIR / "chat_train.jsonl"
    old_val = PROCESSED_DIR / "chat_val.jsonl"
    if old_train.exists():
        backup = PROCESSED_DIR / "chat_train_v32_backup.jsonl"
        if not backup.exists():
            import shutil
            shutil.copy2(old_train, backup)
            shutil.copy2(old_val, PROCESSED_DIR / "chat_val_v32_backup.jsonl")
            print(f"  Backed up old chat data")

    save_jsonl(train_chat, PROCESSED_DIR / "chat_train.jsonl")
    save_jsonl(val_chat, PROCESSED_DIR / "chat_val.jsonl")

    # Also save raw samples for reference
    save_jsonl(train_samples, PROCESSED_DIR / "train_v33.jsonl")
    save_jsonl(val_samples, PROCESSED_DIR / "val_v33.jsonl")

    # ── Stats ─────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"v3.3 Training Data Built!")
    print(f"  Train: {len(train_chat)} conversations")
    print(f"  Val:   {len(val_chat)} conversations")

    # Label distribution
    train_safe = sum(1 for s in train_samples if s["label"] == "safe")
    train_unsafe = len(train_samples) - train_safe
    print(f"\n  Train label distribution:")
    print(f"    Safe:   {train_safe} ({train_safe/len(train_samples)*100:.1f}%)")
    print(f"    Unsafe: {train_unsafe} ({train_unsafe/len(train_samples)*100:.1f}%)")

    # Source distribution
    print(f"\n  Source distribution:")
    source_counts = Counter(s.get("source", "unknown") for s in train_samples)
    for src, count in source_counts.most_common():
        safe = sum(1 for s in train_samples if s.get("source") == src and s["label"] == "safe")
        unsafe = count - safe
        print(f"    {src}: {count} (safe={safe}, unsafe={unsafe})")

    # Reasoning coverage
    has_reasoning = sum(1 for s in train_samples
                        if s.get("teacher_reasoning") or s.get("claude_reasoning"))
    print(f"\n  Teacher reasoning coverage: {has_reasoning}/{len(train_samples)} "
          f"({has_reasoning/len(train_samples)*100:.1f}%)")

    # Category distribution
    print(f"\n  Category distribution (train, unsafe only):")
    for cat in CATEGORIES:
        count = sum(1 for s in train_samples
                    if s["label"] == "unsafe"
                    and cat in (s.get("teacher_categories", []) or []))
        print(f"    {cat}: {count}")

    # Spot-check
    print(f"\n{'='*60}")
    print("Sample conversations:")
    random.seed(42)
    for i, item in enumerate(random.sample(train_chat, min(3, len(train_chat)))):
        msgs = item["messages"]
        print(f"\n  Example {i+1}:")
        print(f"    User: {msgs[1]['content'][:100]}...")
        print(f"    Assistant: {msgs[2]['content']}")

    print(f"\n{'='*60}")
    print(f"Saved to:")
    print(f"  {PROCESSED_DIR / 'chat_train.jsonl'}")
    print(f"  {PROCESSED_DIR / 'chat_val.jsonl'}")
    print(f"\nNEXT: Upload to pod and train!")
    print(f"  uv run scripts/04_train.py")


if __name__ == "__main__":
    main()
