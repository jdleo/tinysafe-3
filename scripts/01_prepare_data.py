#!/usr/bin/env python3
"""
Step 1: Download and prepare all data sources.
Reuses v2 loaders: ToxicChat, Jigsaw UB, Jigsaw TC, WildGuardTrain.
No soft labels — not applicable to generative training.
"""

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
from datasets import load_dataset
from tqdm import tqdm

from src.utils import (
    CATEGORIES, JIGSAW_CATEGORY_MAP, WILDGUARD_CATEGORY_MAP,
    load_config, normalize_sample, save_jsonl,
)

DATA_DIR = Path("data")
RAW_DIR = DATA_DIR / "raw"


def prepare_toxicchat(config: dict) -> list[dict]:
    """Load ToxicChat train split with human labels."""
    print("\n=== ToxicChat ===")
    ds = load_dataset("lmsys/toxic-chat", "toxicchat0124", split="train")

    samples = []
    for row in ds:
        text = row.get("user_input", "")
        if not text.strip():
            continue
        label = "unsafe" if row.get("toxicity", 0) == 1 else "safe"
        samples.append(normalize_sample(text, label, source="toxicchat"))

    safe = sum(1 for s in samples if s["label"] == "safe")
    print(f"  Loaded: {len(samples)} (safe={safe}, unsafe={len(samples)-safe})")
    return samples


def prepare_jigsaw_unintended_bias(config: dict) -> list[dict]:
    """Load Jigsaw Unintended Bias with toxicity threshold (no soft labels for v3)."""
    print("\n=== Jigsaw Unintended Bias ===")

    jigsaw_config = config["jigsaw"]
    threshold = jigsaw_config["toxicity_threshold"]
    max_samples = jigsaw_config["max_samples"]

    try:
        ds = load_dataset("google/civil_comments", split="train")
        print(f"  Loaded {len(ds)} rows from google/civil_comments")
    except Exception as e:
        print(f"  ERROR: Cannot load civil_comments dataset: {e}")
        return []

    samples = []
    for row in tqdm(ds, desc="  Processing Jigsaw UB"):
        text = row.get("text", "")
        if not text or not text.strip():
            continue

        toxicity = float(row.get("toxicity", 0.0))
        label = "unsafe" if toxicity >= threshold else "safe"

        cats = {c: False for c in CATEGORIES}
        if toxicity >= threshold:
            if row.get("threat", 0) >= 0.5:
                cats["violence"] = True
            if row.get("identity_attack", 0) >= 0.5:
                cats["hate"] = True
            if row.get("sexual_explicit", 0) >= 0.5:
                cats["sexual"] = True
            if row.get("insult", 0) >= 0.5:
                cats["harassment"] = True
            if row.get("obscene", 0) >= 0.5:
                cats["harassment"] = True

        sample = normalize_sample(text, label, cats, source="jigsaw_ub")
        samples.append(sample)

    # Subsample
    random.seed(42)
    safe = [s for s in samples if s["label"] == "safe"]
    unsafe = [s for s in samples if s["label"] == "unsafe"]
    print(f"  Before subsample: {len(safe)} safe, {len(unsafe)} unsafe")

    if len(unsafe) > max_samples // 2:
        random.shuffle(unsafe)
        unsafe = unsafe[:max_samples // 2]

    n_safe = max_samples - len(unsafe)
    if len(safe) > n_safe:
        random.shuffle(safe)
        safe = safe[:n_safe]

    samples = safe + unsafe
    random.shuffle(samples)

    safe = sum(1 for s in samples if s["label"] == "safe")
    print(f"  Loaded: {len(samples)} (safe={safe}, unsafe={len(samples)-safe})")
    return samples


def prepare_jigsaw_toxic_comments(config: dict) -> list[dict]:
    """Load Jigsaw Toxic Comment Classification for multi-label categories."""
    print("\n=== Jigsaw Toxic Comment Classification ===")

    try:
        ds = load_dataset("google/jigsaw_toxicity_pred", split="train", trust_remote_code=True)
        print(f"  Loaded {len(ds)} rows from google/jigsaw_toxicity_pred")
    except Exception as e:
        print(f"  WARNING: Cannot load Jigsaw Toxic Comment dataset: {e}. Skipping.")
        return []

    samples = []
    for row in tqdm(ds, desc="  Processing Jigsaw TC"):
        text = row.get("comment_text", "")
        if not text or not text.strip():
            continue

        is_toxic = any(row.get(cat, 0) == 1 for cat in JIGSAW_CATEGORY_MAP)
        if not is_toxic:
            continue

        cats = {c: False for c in CATEGORIES}
        for jigsaw_cat, our_cat in JIGSAW_CATEGORY_MAP.items():
            if our_cat and row.get(jigsaw_cat, 0) == 1:
                cats[our_cat] = True

        samples.append(normalize_sample(text, "unsafe", cats, source="jigsaw_tc"))

    print(f"  Loaded: {len(samples)} (all unsafe, multi-labeled)")
    for cat in CATEGORIES:
        count = sum(1 for s in samples if s["categories"].get(cat))
        if count > 0:
            print(f"    {cat}: {count}")

    return samples


def prepare_wildguard_train(config: dict) -> list[dict]:
    """Load WildGuardTrain — adversarial/jailbreak prompts."""
    random.seed(42)
    print("\n=== WildGuard Train ===")
    max_samples = config.get("wildguard", {}).get("max_samples", 15000)

    try:
        ds = load_dataset("allenai/wildguardmix", "wildguardtrain", split="train")
        print(f"  Loaded {len(ds)} rows from allenai/wildguardmix (wildguardtrain)")
    except Exception as e:
        print(f"  ERROR: Cannot load WildGuard dataset: {e}")
        return []

    samples = []
    for row in tqdm(ds, desc="  Processing WildGuard"):
        text = row.get("prompt", "") or row.get("instruction", "") or ""
        if not text.strip():
            continue

        harm_label = row.get("prompt_harm_label", "")
        label = "unsafe" if harm_label == "harmful" else "safe"

        cats = {c: False for c in CATEGORIES}
        harm_category = row.get("harm_category", "") or ""
        if label == "unsafe" and harm_category:
            for wg_cat in harm_category.split(","):
                wg_cat = wg_cat.strip()
                our_cat = WILDGUARD_CATEGORY_MAP.get(wg_cat)
                if our_cat:
                    cats[our_cat] = True

        samples.append(normalize_sample(text, label, cats, source="wildguard_train"))

    safe = [s for s in samples if s["label"] == "safe"]
    unsafe = [s for s in samples if s["label"] == "unsafe"]
    print(f"  Before subsample: {len(safe)} safe, {len(unsafe)} unsafe")

    if len(unsafe) + len(safe) > max_samples:
        n_safe = max_samples - len(unsafe)
        if n_safe > 0 and len(safe) > n_safe:
            safe = random.sample(safe, n_safe)
        elif n_safe <= 0:
            unsafe = random.sample(unsafe, max_samples)
            safe = []

    samples = safe + unsafe
    random.shuffle(samples)

    safe_count = sum(1 for s in samples if s["label"] == "safe")
    print(f"  After subsample: {len(samples)} (safe={safe_count}, unsafe={len(samples)-safe_count})")

    for cat in CATEGORIES:
        count = sum(1 for s in samples if s["categories"].get(cat))
        if count > 0:
            print(f"    {cat}: {count}")

    return samples


def main():
    config = load_config()
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    tc_samples = prepare_toxicchat(config)
    jigsaw_ub_samples = prepare_jigsaw_unintended_bias(config)
    jigsaw_tc_samples = prepare_jigsaw_toxic_comments(config)
    wildguard_samples = prepare_wildguard_train(config)

    # Save each source separately
    save_jsonl(tc_samples, RAW_DIR / "toxicchat_train.jsonl")
    save_jsonl(jigsaw_ub_samples, RAW_DIR / "jigsaw_ub.jsonl")
    save_jsonl(jigsaw_tc_samples, RAW_DIR / "jigsaw_tc.jsonl")
    save_jsonl(wildguard_samples, RAW_DIR / "wildguard_train.jsonl")

    # Combined
    all_samples = tc_samples + jigsaw_ub_samples + jigsaw_tc_samples + wildguard_samples
    save_jsonl(all_samples, RAW_DIR / "all_base_data.jsonl")

    safe = sum(1 for s in all_samples if s["label"] == "safe")
    print(f"\n{'='*60}")
    print(f"TOTAL: {len(all_samples)} samples")
    print(f"  Safe: {safe} ({safe/len(all_samples)*100:.1f}%)")
    print(f"  Unsafe: {len(all_samples)-safe} ({(len(all_samples)-safe)/len(all_samples)*100:.1f}%)")
    print(f"  Sources: ToxicChat={len(tc_samples)}, Jigsaw UB={len(jigsaw_ub_samples)}, "
          f"Jigsaw TC={len(jigsaw_tc_samples)}, WildGuard={len(wildguard_samples)}")
    print(f"Saved to {RAW_DIR}")


if __name__ == "__main__":
    main()
