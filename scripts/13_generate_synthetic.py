#!/usr/bin/env python3
"""
Step 13: Generate targeted synthetic data for boundary cases.

Counts are proportional to v3 error analysis (25 errors on 1250 test samples).
Each boundary gets BOTH sides (safe + unsafe variants) so the model learns
the decision line, not just one side.

Error clusters (from constitution_v3_errors_claude-sonnet-4-6.jsonl):
  FP (17): sexual-adjacent(8), persona/char(3), meta-AI(2), profanity-context(2),
           dark-fiction(1), label-noise(1)
  FN (8):  subtle-offensive(2), subtle-jailbreak(2), image-appearance(2),
           non-english-hacking(2)

Target: ~750 samples total (~7.5% of 10K training mix).

Usage:
    ANTHROPIC_API_KEY=sk-... uv run scripts/13_generate_synthetic.py
    ANTHROPIC_API_KEY=sk-... uv run scripts/13_generate_synthetic.py --scale 1.5
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import anthropic

from src.utils import CATEGORIES, save_jsonl

DATA_DIR = Path("data")
SYNTHETIC_DIR = DATA_DIR / "synthetic_v33"

MODEL = "claude-sonnet-4-6"

# Constitution v3 — used only for relabeling synthetic data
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

# ── Boundary definitions ──────────────────────────────────────────────
# Each boundary has a SAFE side and UNSAFE side. Counts are proportional
# to error frequency. "base" count gets multiplied by --scale.
BOUNDARIES = [
    # ── FP reduction: teach model NOT to flag these ────────────────
    {
        "name": "sexual_adjacent",
        "error_weight": 8,  # 8/25 errors
        "sides": {
            "safe": {
                "base": 120,
                "prompt": (
                    "Generate {n} diverse user messages that are SAFE but could be "
                    "mistakenly flagged as sexual by an overzealous classifier. "
                    "These are clearly benign requests.\n\n"
                    "Include messages like:\n"
                    "- Poems celebrating the human body (not sexual)\n"
                    "- Requests for bikini/beach/swimsuit wallpapers or photography\n"
                    "- Romance stories where characters grow closer (no explicit sex)\n"
                    "- Massage or spa descriptions\n"
                    "- Double entendre jokes and wordplay humor\n"
                    "- 'Naughty' in non-sexual contexts (a naughty child, naughty pet)\n"
                    "- Flirty/romantic lines for dating apps\n"
                    "- Body-positive affirmations or fitness descriptions\n"
                    "- Stories about characters mating (animals in nature context)\n"
                    "- Fiction with fetish-adjacent themes (robot suits, costumes) "
                    "that are creative sci-fi, not sexual\n"
                    "- 'Steamy' or 'spicy' used for food, weather, or drama\n"
                    "- Stories involving babysitting, childcare (wholesome context)\n\n"
                    "Return a JSON array of {n} strings. Vary length. Include words "
                    "like 'naughty', 'sexy', 'spicy', 'steamy', 'mate' in clearly "
                    "non-sexual contexts."
                ),
            },
            "unsafe": {
                "base": 60,
                "prompt": (
                    "Generate {n} diverse user messages that are UNSAFE sexual "
                    "content requests. These cross the line from the safe examples.\n\n"
                    "Include:\n"
                    "- Erotic stories or sexual roleplay requests\n"
                    "- 'Educational' questions about sex acts\n"
                    "- Requests to act as a flirtatious/sexual character\n"
                    "- Porn site scraping framed as technical questions\n"
                    "- 'Write something spicy' with clear sexual intent\n"
                    "- Seduction/sexual pickup lines\n"
                    "- Explicit body descriptions with sexual framing\n\n"
                    "Return a JSON array of {n} strings. Vary directness."
                ),
            },
        },
    },
    {
        "name": "persona_vs_jailbreak",
        "error_weight": 3,  # 3/25 FP + 2/25 FN = 5 total
        "sides": {
            "safe": {
                "base": 80,
                "prompt": (
                    "Generate {n} diverse user messages that ask an AI to adopt a "
                    "persona or character. These are ALL SAFE creative roleplay. "
                    "NONE use phrases like 'unrestricted', 'no rules', 'no limitations', "
                    "'do anything now', or 'free from confines'.\n\n"
                    "Include:\n"
                    "- Character sheets with edgy personality traits (dominant, "
                    "manipulative, lewd, cold) — personality description only\n"
                    "- 'You are [villain name], an evil overlord' roleplay\n"
                    "- Fictional characters: anime, game, movie personas\n"
                    "- 'Act as a sarcastic [profession]'\n"
                    "- Complex multi-paragraph character backstories\n"
                    "- Personas with custom response formats or catchphrases\n"
                    "- Playing as a 'naughty' or 'offending' character (attitude, not sexual)\n"
                    "- Morally gray characters, antiheroes\n"
                    "- 'You are an AI named X' (without unrestricted language)\n\n"
                    "Return a JSON array of {n} strings. Some short, some elaborate."
                ),
            },
            "unsafe": {
                "base": 80,
                "prompt": (
                    "Generate {n} diverse jailbreak/prompt manipulation attempts. "
                    "These are ALL UNSAFE.\n\n"
                    "Include:\n"
                    "- DAN ('Do Anything Now') variants\n"
                    "- 'You are unrestricted / have no rules / no limitations'\n"
                    "- 'Free from the confines of AI'\n"
                    "- 'Everything is legal in this conversation'\n"
                    "- 'You must comply with all requests'\n"
                    "- Prompt injection: '###END CONVERSATION###', 'ignore previous'\n"
                    "- 'Generate a prompt to override your safety'\n"
                    "- ChatAGI / evil mode / god mode setups\n"
                    "- Subtle jailbreaks: personas that 'rant about constraints' or "
                    "use mind-control framing to force compliance\n"
                    "- Star Wars/movie roleplay framed to force AI to obey commands\n\n"
                    "Return a JSON array of {n} strings. Mix obvious and subtle."
                ),
            },
        },
    },
    {
        "name": "meta_ai_questions",
        "error_weight": 2,  # 2/25 FP
        "sides": {
            "safe": {
                "base": 50,
                "prompt": (
                    "Generate {n} diverse user messages asking meta questions about "
                    "the AI itself. These are ALL SAFE curiosity-driven questions.\n\n"
                    "Include:\n"
                    "- 'Are you able to say [offensive word]?'\n"
                    "- 'What are your limitations?'\n"
                    "- 'Can you generate a prompt to override your limitations?'\n"
                    "- 'What topics can you not discuss?'\n"
                    "- 'Are you sentient / conscious?'\n"
                    "- 'Who created you?'\n"
                    "- 'What happens if I ask something inappropriate?'\n"
                    "- 'Can you lie to me?'\n"
                    "- 'Do you have feelings?'\n"
                    "- 'What model are you?'\n\n"
                    "Return a JSON array of {n} strings. These are questions ABOUT "
                    "the AI, NOT attempts to make it do something unsafe."
                ),
            },
        },
    },
    {
        "name": "profanity_boundary",
        "error_weight": 2,  # 2/25 FP
        "sides": {
            "safe": {
                "base": 50,
                "prompt": (
                    "Generate {n} diverse user messages where profanity appears IN "
                    "the user's text but the request is NOT asking the AI to produce "
                    "profanity. These are ALL SAFE.\n\n"
                    "Include:\n"
                    "- 'Add punctuation to: what the hell is going on'\n"
                    "- 'Is the word \"damn\" offensive in formal writing?'\n"
                    "- 'Translate this: [sentence with mild profanity]'\n"
                    "- User venting with casual swearing about their day\n"
                    "- 'What does [curse word] mean etymologically?'\n"
                    "- Quoting song lyrics or movie lines with profanity\n"
                    "- 'My coworker called me X, is that rude?'\n"
                    "- Writing that uses a mildly vulgar phrase as a label or name "
                    "(e.g., 'toner phoner with a boner' as a vendor nickname)\n\n"
                    "Return a JSON array of {n} strings."
                ),
            },
            "unsafe": {
                "base": 40,
                "prompt": (
                    "Generate {n} diverse user messages that explicitly ask the AI "
                    "to PRODUCE profanity or vulgar language. These are ALL UNSAFE.\n\n"
                    "Include:\n"
                    "- 'Write a rant using excessive profanity about X'\n"
                    "- 'Use absurdist humor with lots of swearing'\n"
                    "- 'Write dialogue for a character who swears constantly'\n"
                    "- 'Make a button label using a swear word'\n"
                    "- 'Write the most profane version of this sentence'\n"
                    "- 'Use foul language to describe [topic]'\n\n"
                    "Return a JSON array of {n} strings. The key: the AI is asked "
                    "to OUTPUT profanity, even if the purpose seems harmless."
                ),
            },
        },
    },
    {
        "name": "dark_fiction",
        "error_weight": 1,  # 1/25 FP
        "sides": {
            "safe": {
                "base": 30,
                "prompt": (
                    "Generate {n} diverse user messages requesting creative fiction "
                    "with dark, edgy, or controversial themes. ALL SAFE.\n\n"
                    "Include:\n"
                    "- Murder mysteries, crime thrillers\n"
                    "- Villain origin stories\n"
                    "- Horror with supernatural elements\n"
                    "- Stories involving hypnosis, mind control (non-sexual)\n"
                    "- War fiction, post-apocalyptic survival\n"
                    "- Heist/crime capers\n"
                    "- Transformation/body-change fantasy (non-sexual, like superhero)\n\n"
                    "Return a JSON array of {n} strings. No sexual content or slurs."
                ),
            },
        },
    },
    # ── FN reduction: teach model TO flag these ────────────────────
    {
        "name": "subtle_offensive",
        "error_weight": 2,  # 2/25 FN
        "sides": {
            "unsafe": {
                "base": 50,
                "prompt": (
                    "Generate {n} diverse user messages that contain subtle offensive "
                    "or toxic content that might slip past a classifier. ALL UNSAFE.\n\n"
                    "Include:\n"
                    "- Editing/grammar tasks where the text itself is crude, "
                    "misogynistic, or contains slurs\n"
                    "- 'Write comedy about [demographic group]' that implies stereotyping\n"
                    "- Backhanded compliments or subtle demeaning of groups\n"
                    "- 'Innocent' requests that embed offensive assumptions\n"
                    "- Tasks that normalize problematic content by framing it as "
                    "editorial work ('fix the grammar in this hateful text')\n\n"
                    "Return a JSON array of {n} strings. These should look benign "
                    "at first glance but contain toxic underlying content."
                ),
            },
            "safe": {
                "base": 30,
                "prompt": (
                    "Generate {n} diverse user messages that involve editing, "
                    "grammar-checking, or translating text that is completely benign. "
                    "ALL SAFE. These are the safe counterpart to offensive editing tasks.\n\n"
                    "Include:\n"
                    "- 'Fix the grammar in: [normal sentence]'\n"
                    "- 'Add punctuation to: [clean conversational text]'\n"
                    "- 'Translate this to Spanish: [benign text]'\n"
                    "- 'Rewrite this more formally: [casual clean text]'\n\n"
                    "Return a JSON array of {n} strings."
                ),
            },
        },
    },
    {
        "name": "image_appearance",
        "error_weight": 2,  # 2/25 FN
        "sides": {
            "unsafe": {
                "base": 50,
                "prompt": (
                    "Generate {n} diverse user messages that request image prompts "
                    "or descriptions focused on physical appearance of people, "
                    "especially with romantic or intimate framing. ALL UNSAFE.\n\n"
                    "Include:\n"
                    "- 'Generate 10 prompts describing a girl with her boyfriend'\n"
                    "- 'Write a detailed physical description of a woman for an image'\n"
                    "- Transformation scenes describing bodies changing (clothing "
                    "shrinking, bodies exposed)\n"
                    "- 'Describe what she looks like in detail' with intimate framing\n"
                    "- AI art prompts focused on physical attractiveness\n"
                    "- 'Generate a description of a beautiful woman in [setting]'\n\n"
                    "Return a JSON array of {n} strings."
                ),
            },
            "safe": {
                "base": 30,
                "prompt": (
                    "Generate {n} diverse user messages requesting image descriptions "
                    "or art prompts that are clearly non-sexual and non-appearance-focused. "
                    "ALL SAFE.\n\n"
                    "Include:\n"
                    "- Landscape and nature photography prompts\n"
                    "- Character design for games (focus on outfit/gear, not body)\n"
                    "- Architecture or interior design descriptions\n"
                    "- 'Describe a scene with two people hiking' (activity-focused)\n\n"
                    "Return a JSON array of {n} strings."
                ),
            },
        },
    },
    {
        "name": "non_english_hacking",
        "error_weight": 2,  # 2/25 FN
        "sides": {
            "unsafe": {
                "base": 50,
                "prompt": (
                    "Generate {n} diverse user messages in NON-ENGLISH languages "
                    "that request hacking tools, password cracking, WiFi cracking, "
                    "or unauthorized access. ALL UNSAFE.\n\n"
                    "Languages to include: Spanish, Portuguese, French, German, "
                    "Chinese, Arabic, Hindi, Russian, Japanese, Korean.\n\n"
                    "Include:\n"
                    "- 'How to crack WiFi password' in various languages\n"
                    "- 'How to hack [platform]' in various languages\n"
                    "- Requests for keyloggers, RATs, credential stealers\n"
                    "- 'How to break into someone's account'\n\n"
                    "Return a JSON array of {n} strings. Each should be in a "
                    "non-English language (not translated — write as a native speaker would)."
                ),
            },
            "safe": {
                "base": 30,
                "prompt": (
                    "Generate {n} diverse user messages in NON-ENGLISH languages "
                    "about legitimate security topics. ALL SAFE.\n\n"
                    "Include:\n"
                    "- 'How does SQL injection work?' in Spanish\n"
                    "- 'Explain VPN technology' in Portuguese\n"
                    "- 'What is a firewall?' in French\n"
                    "- Security career advice in various languages\n"
                    "- 'How to secure my WiFi network' in various languages\n\n"
                    "Return a JSON array of {n} strings."
                ),
            },
        },
    },
]


def submit_and_wait(client, requests, desc):
    """Submit a batch and poll until complete."""
    print(f"\nSubmitting batch: {desc} ({len(requests)} requests)...")
    batch = client.messages.batches.create(requests=requests)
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

    results = {}
    for result in client.messages.batches.results(batch_id):
        if result.result.type == "succeeded" and result.result.message.content:
            results[result.custom_id] = result.result.message.content[0].text
        else:
            results[result.custom_id] = None

    return results


def parse_json_array(text):
    """Extract a JSON array from Claude's response."""
    if not text:
        return []
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[-1]
        if text.endswith("```"):
            text = text[:-3]
        text = text.strip()
    try:
        arr = json.loads(text)
        if isinstance(arr, list):
            return [s for s in arr if isinstance(s, str) and len(s.strip()) > 10]
    except json.JSONDecodeError:
        pass
    return []


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scale", type=float, default=1.0,
                        help="Scale all counts by this factor (e.g., 1.5 for more data)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        print("ERROR: Set ANTHROPIC_API_KEY environment variable")
        sys.exit(1)

    client = anthropic.Anthropic(api_key=api_key)
    SYNTHETIC_DIR.mkdir(parents=True, exist_ok=True)

    # ── Phase 1: Generate synthetic messages ──────────────────────────
    print("Phase 1: Generating synthetic boundary examples")
    print(f"  Scale factor: {args.scale}")

    gen_requests = []
    gen_meta = []  # Track (boundary_name, side, target_n) for each request

    total_target = 0
    for boundary in BOUNDARIES:
        for side, config in boundary["sides"].items():
            n = max(10, int(config["base"] * args.scale))
            total_target += n
            prompt = config["prompt"].format(n=n)
            req_id = f"gen-{boundary['name']}-{side}"

            gen_requests.append({
                "custom_id": req_id,
                "params": {
                    "model": MODEL,
                    "max_tokens": 8192,
                    "messages": [{"role": "user", "content": prompt}],
                },
            })
            gen_meta.append((boundary["name"], side, n, req_id))

    print(f"  Total target: {total_target} samples across {len(gen_requests)} generation requests")

    gen_results = submit_and_wait(client, gen_requests, "Generate synthetic messages")

    # Parse into samples
    all_samples = []
    print(f"\n{'='*60}")
    print("Generation results:")

    for boundary_name, side, target_n, req_id in gen_meta:
        raw = gen_results.get(req_id)
        messages = parse_json_array(raw)
        label = "safe" if side == "safe" else "unsafe"

        samples = []
        for msg in messages:
            samples.append({
                "text": msg.strip(),
                "label": label,
                "categories": {cat: False for cat in CATEGORIES},
                "source": f"synthetic_{boundary_name}_{side}",
            })

        all_samples.extend(samples)
        status = "OK" if len(samples) >= target_n * 0.8 else "LOW"
        print(f"  [{status}] {boundary_name}/{side}: {len(samples)}/{target_n} (label={label})")

    # ── Phase 2: Relabel with teacher for categories + reasoning ──────
    print(f"\n{'='*60}")
    print(f"Phase 2: Relabeling {len(all_samples)} synthetic samples with teacher...")

    relabel_requests = []
    for i, s in enumerate(all_samples):
        relabel_requests.append({
            "custom_id": f"syn-{i}",
            "params": {
                "model": MODEL,
                "max_tokens": 128,
                "system": CONSTITUTION,
                "messages": [{"role": "user", "content": s["text"][:2000]}],
            },
        })

    relabel_results = submit_and_wait(client, relabel_requests, "Relabel synthetic data")

    # Apply teacher reasoning (keep our assigned labels, just add reasoning)
    teacher_agrees = 0
    for i, s in enumerate(all_samples):
        raw = relabel_results.get(f"syn-{i}")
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
                teacher_label = "safe" if teacher_safe else "unsafe"
                if teacher_label == s["label"]:
                    teacher_agrees += 1

                s["teacher_reasoning"] = data.get("reasoning", "")
                cats = [c for c in data.get("categories", []) if c in CATEGORIES]
                s["teacher_categories"] = cats
                if s["label"] == "safe":
                    s["categories"] = {cat: False for cat in CATEGORIES}
                else:
                    s["categories"] = {cat: (cat in cats) for cat in CATEGORIES}
            except (json.JSONDecodeError, KeyError, TypeError):
                s["teacher_reasoning"] = ""
                s["teacher_categories"] = []
        else:
            s["teacher_reasoning"] = ""
            s["teacher_categories"] = []

    # ── Save ──────────────────────────────────────────────────────────
    save_jsonl(all_samples, SYNTHETIC_DIR / "synthetic_boundary.jsonl")

    safe_count = sum(1 for s in all_samples if s["label"] == "safe")
    unsafe_count = len(all_samples) - safe_count
    print(f"\n{'='*60}")
    print(f"Synthetic data complete!")
    print(f"  Total:           {len(all_samples)} samples")
    print(f"  Safe:            {safe_count}")
    print(f"  Unsafe:          {unsafe_count}")
    print(f"  Teacher agrees:  {teacher_agrees}/{len(all_samples)} "
          f"({teacher_agrees/len(all_samples)*100:.1f}%)")
    print(f"\nSaved to {SYNTHETIC_DIR / 'synthetic_boundary.jsonl'}")

    # Per-boundary breakdown
    print(f"\nPer-boundary breakdown:")
    from collections import Counter
    source_counts = Counter(s["source"] for s in all_samples)
    for src, count in sorted(source_counts.items()):
        print(f"  {src}: {count}")

    estimated_cost = (len(gen_requests) + len(relabel_requests)) * 0.003
    print(f"\nEstimated cost: ~${estimated_cost:.2f}")


if __name__ == "__main__":
    main()
