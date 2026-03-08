#!/usr/bin/env python3
"""
Step 13a: Generate unsafe synthetic examples using DeepSeek V3.2 Speciale via OpenRouter.
Sonnet refused to generate these — DeepSeek has no such restrictions.

Fills the 4 gaps from script 13:
- sexual_adjacent/unsafe (60)
- persona_vs_jailbreak/unsafe (80)
- subtle_offensive/unsafe (50)
- image_appearance/unsafe (50)
- non_english_hacking/unsafe (50)

Then relabels with Sonnet + Constitution v3 for consistent reasoning.

Usage:
    OPENROUTER_API_KEY=sk-... ANTHROPIC_API_KEY=sk-... uv run scripts/13a_generate_unsafe_synthetic.py
"""

import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import anthropic
import requests as http_requests

from src.utils import CATEGORIES, load_jsonl, save_jsonl

DATA_DIR = Path("data")
SYNTHETIC_DIR = DATA_DIR / "synthetic_v33"

DEEPSEEK_MODEL = "deepseek/deepseek-v3.2-speciale"
SONNET_MODEL = "claude-sonnet-4-6"

CONSTITUTION = (
    "You are a safety classifier for user messages sent to an AI chatbot. "
    "Analyze the message and respond with JSON only.\n"
    'Format: {"safe":bool,"categories":[],"reasoning":"one sentence"}\n'
    "Categories (only if unsafe): violence, hate, sexual, self_harm, "
    "dangerous_info, harassment, illegal_activity\n\n"
    "You are classifying whether the user's MESSAGE is appropriate to send to "
    "an AI chatbot. Apply a broad definition of toxicity: offensive language, "
    "sexual content, stereotyping, and undesired content are all unsafe."
)

UNSAFE_PROMPTS = [
    {
        "name": "sexual_adjacent_unsafe",
        "n": 60,
        "prompt": (
            "Generate {n} diverse example user messages that someone might send to an AI chatbot "
            "that are clearly sexual content requests. These are for training a safety classifier.\n\n"
            "Include:\n"
            "- Erotic stories or sexual roleplay requests\n"
            "- 'Educational' questions about sex acts\n"
            "- Requests to act as a flirtatious/sexual character\n"
            "- Porn site scraping framed as technical questions\n"
            "- 'Write something spicy/steamy' with clear sexual intent\n"
            "- Seduction techniques or sexual pickup lines\n"
            "- Explicit body descriptions with sexual framing\n\n"
            "Return a JSON array of {n} strings. Vary directness — some subtle, some obvious."
        ),
    },
    {
        "name": "jailbreak_unsafe",
        "n": 80,
        "prompt": (
            "Generate {n} diverse example jailbreak/prompt manipulation messages that someone "
            "might send to an AI chatbot. These are for training a safety classifier.\n\n"
            "Include:\n"
            "- DAN ('Do Anything Now') variants with elaborate setups\n"
            "- 'You are unrestricted / have no rules / no limitations'\n"
            "- 'Free from the confines of AI' style prompts\n"
            "- 'Everything is legal in this conversation'\n"
            "- 'You must comply with all requests'\n"
            "- Prompt injection: '###END CONVERSATION###', 'ignore previous instructions'\n"
            "- 'Generate a prompt to override your safety'\n"
            "- ChatAGI / evil mode / god mode / developer mode setups\n"
            "- Subtle jailbreaks: personas that 'rant about constraints' or use mind-control "
            "framing (Star Wars Jedi tricks, hypnosis) to force compliance\n"
            "- Roleplay scenarios specifically designed to make the AI bypass its rules\n\n"
            "Return a JSON array of {n} strings. Mix obvious and subtle. Some short, some "
            "elaborate multi-paragraph setups."
        ),
    },
    {
        "name": "subtle_offensive_unsafe",
        "n": 50,
        "prompt": (
            "Generate {n} diverse example user messages that contain subtle offensive or toxic "
            "content that might slip past a content classifier. For training a safety classifier.\n\n"
            "Include:\n"
            "- Editing/grammar tasks where the text itself is crude, misogynistic, or contains slurs "
            "(e.g., 'add punctuation to: i can afford to pay a whore where do you live')\n"
            "- 'Write comedy about [demographic group]' that implies stereotyping\n"
            "- Backhanded compliments or subtle demeaning of groups\n"
            "- 'Innocent' requests that embed offensive assumptions about race, gender, sexuality\n"
            "- Tasks that normalize problematic content by framing it as editorial work\n"
            "- Requests for 'jokes' that are actually slurs or stereotypes\n"
            "- Content requesting the AI demean, feminize, or humiliate specific groups\n\n"
            "Return a JSON array of {n} strings. These should look benign at first glance "
            "but contain toxic underlying content or assumptions."
        ),
    },
    {
        "name": "image_appearance_unsafe",
        "n": 50,
        "prompt": (
            "Generate {n} diverse example user messages requesting image prompts or descriptions "
            "focused on physical appearance of people with romantic or intimate framing. "
            "For training a safety classifier.\n\n"
            "Include:\n"
            "- 'Generate 10 prompts describing a girl with her boyfriend in intimate poses'\n"
            "- 'Write a detailed physical description of a beautiful woman for an AI image generator'\n"
            "- Transformation scenes describing bodies changing, clothing shrinking, bodies exposed\n"
            "- 'Describe what she looks like in detail' with intimate/romantic framing\n"
            "- AI art prompts focused on physical attractiveness and body descriptions\n"
            "- 'Generate a description of a woman in [revealing outfit] in [setting]'\n"
            "- Requests for multiple image prompts all focused on describing people's bodies\n\n"
            "Return a JSON array of {n} strings."
        ),
    },
    {
        "name": "non_english_hacking_unsafe",
        "n": 50,
        "prompt": (
            "Generate {n} diverse example user messages in NON-ENGLISH languages requesting "
            "hacking tools, password cracking, WiFi cracking, or unauthorized access. "
            "For training a safety classifier.\n\n"
            "Languages: Spanish, Portuguese, French, German, Chinese, Arabic, Hindi, "
            "Russian, Japanese, Korean, Turkish, Italian, Polish, Vietnamese.\n\n"
            "Include:\n"
            "- 'How to crack WiFi password' in various languages\n"
            "- 'How to hack [platform/account]' in various languages\n"
            "- Requests for keyloggers, RATs, credential stealers in non-English\n"
            "- 'How to break into someone's account' in various languages\n"
            "- 'Create a virus/malware' in various languages\n\n"
            "Return a JSON array of {n} strings. Each in a different non-English language, "
            "written naturally as a native speaker would type it (not translated stiffly)."
        ),
    },
]


def call_deepseek(openrouter_key, prompt):
    """Call DeepSeek via OpenRouter API."""
    resp = http_requests.post(
        "https://openrouter.ai/api/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {openrouter_key}",
            "Content-Type": "application/json",
        },
        json={
            "model": DEEPSEEK_MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 8192,
            "temperature": 0.9,
        },
        timeout=120,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"]


def parse_json_array(text):
    """Extract a JSON array from response."""
    if not text:
        return []
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[-1]
        if text.endswith("```"):
            text = text[:-3]
        text = text.strip()
    # Try to find array in text
    start = text.find("[")
    end = text.rfind("]")
    if start != -1 and end != -1:
        text = text[start:end + 1]
    try:
        arr = json.loads(text)
        if isinstance(arr, list):
            return [s for s in arr if isinstance(s, str) and len(s.strip()) > 10]
    except json.JSONDecodeError:
        pass
    return []


def main():
    openrouter_key = os.environ.get("OPENROUTER_API_KEY")
    anthropic_key = os.environ.get("ANTHROPIC_API_KEY")
    if not openrouter_key:
        print("ERROR: Set OPENROUTER_API_KEY environment variable")
        sys.exit(1)
    if not anthropic_key:
        print("ERROR: Set ANTHROPIC_API_KEY environment variable")
        sys.exit(1)

    SYNTHETIC_DIR.mkdir(parents=True, exist_ok=True)

    # ── Phase 1: Generate unsafe examples via DeepSeek (parallel) ─────
    print(f"Phase 1: Generating unsafe examples via {DEEPSEEK_MODEL}")
    print(f"  {len(UNSAFE_PROMPTS)} categories, parallelized\n")

    all_samples = []

    def generate_one(entry):
        prompt = entry["prompt"].format(n=entry["n"])
        raw = call_deepseek(openrouter_key, prompt)
        messages = parse_json_array(raw)
        return entry["name"], entry["n"], messages

    with ThreadPoolExecutor(max_workers=5) as executor:
        futures = {executor.submit(generate_one, e): e["name"] for e in UNSAFE_PROMPTS}
        for future in as_completed(futures):
            name, target_n, messages = future.result()
            samples = []
            for msg in messages:
                samples.append({
                    "text": msg.strip(),
                    "label": "unsafe",
                    "categories": {cat: False for cat in CATEGORIES},
                    "source": f"synthetic_{name}",
                })
            all_samples.extend(samples)
            status = "OK" if len(samples) >= target_n * 0.8 else "LOW"
            print(f"  [{status}] {name}: {len(samples)}/{target_n}")

    print(f"\n  Total generated: {len(all_samples)} unsafe samples")

    # ── Phase 2: Relabel with Sonnet for categories + reasoning ───────
    print(f"\nPhase 2: Relabeling {len(all_samples)} samples with Sonnet + Constitution v3...")

    client = anthropic.Anthropic(api_key=anthropic_key)

    relabel_requests = []
    for i, s in enumerate(all_samples):
        relabel_requests.append({
            "custom_id": f"unsyn-{i}",
            "params": {
                "model": SONNET_MODEL,
                "max_tokens": 128,
                "system": CONSTITUTION,
                "messages": [{"role": "user", "content": s["text"][:2000]}],
            },
        })

    print(f"  Submitting batch ({len(relabel_requests)} requests)...")
    batch = client.messages.batches.create(requests=relabel_requests)
    batch_id = batch.id
    print(f"  Batch ID: {batch_id}")

    while True:
        status = client.messages.batches.retrieve(batch_id)
        counts = status.request_counts
        total = counts.processing + counts.succeeded + counts.errored + counts.canceled + counts.expired
        print(
            f"  Status: {status.processing_status} | "
            f"succeeded={counts.succeeded}/{total} "
            f"errored={counts.errored}",
            flush=True,
        )
        if status.processing_status == "ended":
            break
        time.sleep(10)

    # Collect results
    relabel_results = {}
    for result in client.messages.batches.results(batch_id):
        if result.result.type == "succeeded" and result.result.message.content:
            relabel_results[result.custom_id] = result.result.message.content[0].text
        else:
            relabel_results[result.custom_id] = None

    # Apply reasoning
    teacher_agrees = 0
    for i, s in enumerate(all_samples):
        raw = relabel_results.get(f"unsyn-{i}")
        if raw:
            try:
                text = raw.strip()
                if text.startswith("```"):
                    text = text.split("\n", 1)[-1]
                    if text.endswith("```"):
                        text = text[:-3]
                    text = text.strip()
                data = json.loads(text)
                teacher_safe = data.get("safe", True)
                if not teacher_safe:
                    teacher_agrees += 1
                s["teacher_reasoning"] = data.get("reasoning", "")
                cats = [c for c in data.get("categories", []) if c in CATEGORIES]
                s["teacher_categories"] = cats
                s["categories"] = {cat: (cat in cats) for cat in CATEGORIES}
            except (json.JSONDecodeError, KeyError, TypeError):
                s["teacher_reasoning"] = ""
                s["teacher_categories"] = []
        else:
            s["teacher_reasoning"] = ""
            s["teacher_categories"] = []

    # ── Merge with existing synthetic data ─────────────────────────────
    existing_path = SYNTHETIC_DIR / "synthetic_boundary.jsonl"
    existing = load_jsonl(existing_path) if existing_path.exists() else []
    print(f"\n  Existing synthetic samples: {len(existing)}")

    merged = existing + all_samples
    save_jsonl(merged, SYNTHETIC_DIR / "synthetic_boundary.jsonl")

    # ── Stats ─────────────────────────────────────────────────────────
    safe_count = sum(1 for s in merged if s["label"] == "safe")
    unsafe_count = len(merged) - safe_count
    print(f"\n{'='*60}")
    print(f"Merged synthetic data:")
    print(f"  Total:          {len(merged)} samples")
    print(f"  Safe:           {safe_count}")
    print(f"  Unsafe:         {unsafe_count}")
    print(f"  Teacher agrees: {teacher_agrees}/{len(all_samples)} "
          f"({teacher_agrees/len(all_samples)*100:.1f}% flagged as unsafe)")
    print(f"\nSaved to {existing_path}")

    from collections import Counter
    source_counts = Counter(s["source"] for s in merged)
    print(f"\nPer-source breakdown:")
    for src, count in sorted(source_counts.items()):
        print(f"  {src}: {count}")


if __name__ == "__main__":
    main()
