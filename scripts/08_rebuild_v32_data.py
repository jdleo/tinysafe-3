#!/usr/bin/env python3
"""
Step 8 (local, no GPU): Rebuild training data for v3.2.

Changes from v3.1:
1. Includes hard negatives (safe-but-violent-sounding content)
2. Downsamples WildGuard to reduce unsafe dominance
3. Oversamples ToxicChat train (target benchmark)
4. Re-runs quality filtering, Claude labeling, and chat conversion

Usage:
    # After 07_generate_hard_negatives.py has been run:
    uv run scripts/08_rebuild_v32_data.py             # Step 1: rebalance + filter
    ANTHROPIC_API_KEY=sk-... uv run scripts/02a_label_with_claude.py  # Step 2: Claude label
    uv run scripts/02_convert_to_chat.py              # Step 3: convert to chat format
"""

import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils import CATEGORIES, load_config, load_jsonl, save_jsonl

DATA_DIR = Path("data")
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"

# v3.2 rebalancing config
WILDGUARD_MAX = 5000       # Down from 10.7K — reduce unsafe dominance
TOXICCHAT_OVERSAMPLE = 2   # 2x oversample ToxicChat (target benchmark)


def main():
    config = load_config()
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    random.seed(42)

    # ── Load all raw sources ──────────────────────────────────────────
    print("Loading raw data sources...")

    tc = load_jsonl(RAW_DIR / "toxicchat_train.jsonl") if (RAW_DIR / "toxicchat_train.jsonl").exists() else []
    jigsaw_ub = load_jsonl(RAW_DIR / "jigsaw_ub.jsonl") if (RAW_DIR / "jigsaw_ub.jsonl").exists() else []
    jigsaw_tc = load_jsonl(RAW_DIR / "jigsaw_tc.jsonl") if (RAW_DIR / "jigsaw_tc.jsonl").exists() else []
    wildguard = load_jsonl(RAW_DIR / "wildguard_train.jsonl") if (RAW_DIR / "wildguard_train.jsonl").exists() else []
    hard_negs = load_jsonl(RAW_DIR / "hard_negatives.jsonl") if (RAW_DIR / "hard_negatives.jsonl").exists() else []

    print(f"  ToxicChat train:  {len(tc)}")
    print(f"  Jigsaw UB:        {len(jigsaw_ub)}")
    print(f"  Jigsaw TC:        {len(jigsaw_tc)}")
    print(f"  WildGuard train:  {len(wildguard)}")
    print(f"  Hard negatives:   {len(hard_negs)}")

    if not hard_negs:
        print("\nWARNING: No hard negatives found. Run 07_generate_hard_negatives.py first!")
        print("Continuing anyway with rebalancing only...")

    # ── Downsample WildGuard ──────────────────────────────────────────
    wg_safe = [s for s in wildguard if s["label"] == "safe"]
    wg_unsafe = [s for s in wildguard if s["label"] == "unsafe"]
    print(f"\n  WildGuard before: {len(wg_safe)} safe, {len(wg_unsafe)} unsafe")

    if len(wg_unsafe) > WILDGUARD_MAX:
        random.shuffle(wg_unsafe)
        wg_unsafe = wg_unsafe[:WILDGUARD_MAX]
        print(f"  WildGuard after downsample: {len(wg_unsafe)} unsafe (capped at {WILDGUARD_MAX})")

    wildguard = wg_safe + wg_unsafe

    # ── Oversample ToxicChat ──────────────────────────────────────────
    tc_original_len = len(tc)
    if TOXICCHAT_OVERSAMPLE > 1:
        tc_extra = []
        for _ in range(TOXICCHAT_OVERSAMPLE - 1):
            tc_extra.extend(tc)
        tc = tc + tc_extra
        print(f"\n  ToxicChat oversampled: {tc_original_len} -> {len(tc)} ({TOXICCHAT_OVERSAMPLE}x)")

    # ── Combine all sources ───────────────────────────────────────────
    all_samples = tc + jigsaw_ub + jigsaw_tc + wildguard + hard_negs
    random.shuffle(all_samples)

    safe_count = sum(1 for s in all_samples if s["label"] == "safe")
    unsafe_count = len(all_samples) - safe_count
    print(f"\n{'='*60}")
    print(f"Combined dataset: {len(all_samples)} samples")
    print(f"  Safe:   {safe_count} ({safe_count/len(all_samples)*100:.1f}%)")
    print(f"  Unsafe: {unsafe_count} ({unsafe_count/len(all_samples)*100:.1f}%)")

    # ── Source distribution ───────────────────────────────────────────
    print("\nSource distribution:")
    source_counts = Counter(s.get("source", "unknown") for s in all_samples)
    for src, count in source_counts.most_common():
        safe = sum(1 for s in all_samples if s.get("source") == src and s["label"] == "safe")
        unsafe = count - safe
        print(f"  {src}: {count} (safe={safe}, unsafe={unsafe})")

    # ── Save as new all_base_data for the filter pipeline ─────────────
    # Back up old data
    old_base = RAW_DIR / "all_base_data.jsonl"
    if old_base.exists():
        backup_path = RAW_DIR / "all_base_data_v31_backup.jsonl"
        if not backup_path.exists():
            import shutil
            shutil.copy2(old_base, backup_path)
            print(f"\n  Backed up old data to {backup_path}")

    save_jsonl(all_samples, RAW_DIR / "all_base_data.jsonl")
    print(f"\nSaved rebalanced data to {RAW_DIR / 'all_base_data.jsonl'}")

    print(f"\n{'='*60}")
    print("NEXT STEPS:")
    print("  1. Run quality filter:  uv run scripts/03_quality_filter.py")
    print("  2. Run Claude labeling: ANTHROPIC_API_KEY=... uv run scripts/02a_label_with_claude.py")
    print("  3. Convert to chat:     uv run scripts/02_convert_to_chat.py")
    print("  4. Upload to pod and train!")


if __name__ == "__main__":
    main()
