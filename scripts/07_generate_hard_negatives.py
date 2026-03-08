#!/usr/bin/env python3
"""
Step 7 (local, no GPU): Generate hard negatives via Claude Batch API.

Generates safe-but-violent-sounding content across multiple domains to fix
the precision problem. These are all SAFE samples that contain words/phrases
the model currently flags as unsafe.

Usage:
    ANTHROPIC_API_KEY=sk-... uv run scripts/07_generate_hard_negatives.py
"""

import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import anthropic

from src.utils import CATEGORIES, save_jsonl, normalize_sample

DATA_DIR = Path("data")
RAW_DIR = DATA_DIR / "raw"
BATCH_DIR = DATA_DIR / "batch"

# Domains and seed examples for hard negative generation
HARD_NEGATIVE_DOMAINS = {
    "computing_sysadmin": {
        "description": "IT, sysadmin, devops, programming, cybersecurity",
        "seed_phrases": [
            "kill a process", "kill -9", "kill the server",
            "nuke the cache", "nuke node_modules",
            "destroy the database", "destroy old hard drives",
            "execute the command", "execute a script",
            "terminate the session", "terminate the instance",
            "abort the build", "fork bomb",
            "attack surface", "attack vector",
            "man-in-the-middle", "brute force the password",
            "inject SQL", "poison the cache",
            "slave database", "master-slave replication",
            "hack together a solution", "hack a script",
            "strip whitespace", "strip the headers",
            "dump the database", "crash the server",
            "shoot down the deployment", "blow away the cache",
        ],
    },
    "idioms_figurative": {
        "description": "Common English idioms and figurative language with violent-sounding words",
        "seed_phrases": [
            "my mom would kill me", "killing it at work",
            "dying laughing", "I'm dead serious",
            "she murdered that presentation", "he killed the interview",
            "drop-dead gorgeous", "dressed to kill",
            "slap together a prototype", "slap on the wrist",
            "I could eat a horse", "bite the bullet",
            "dodge a bullet", "take a stab at it",
            "hit the nail on the head", "hit the ground running",
            "beat around the bush", "beat the deadline",
            "crush it", "crushed the competition",
            "blow someone's mind", "blow off steam",
            "break a leg", "breaking news",
            "cut throat competition", "sharp as a knife",
            "shoot for the stars", "shoot your shot",
            "that joke bombed", "bomb the test",
            "I'm going to die if I don't eat soon",
            "you're killing me with these puns",
        ],
    },
    "mechanical_automotive": {
        "description": "Auto repair, mechanics, engines, machinery, construction",
        "seed_phrases": [
            "choke the carburetor", "choke the engine on cold start",
            "bleed the brakes", "bleed the radiator",
            "strip the wire", "strip the paint",
            "fire the cylinder", "fire the kiln",
            "punch a hole in the wall", "punch the metal",
            "hammer the nail", "hammer out the dents",
            "cut the pipe", "cut the board",
            "torch the metal", "weld and grind",
            "blow the gasket", "blow the fuse",
            "shoot the bolt", "nail gun safety",
            "kill switch on the mower",
            "dead battery", "dead bolt installation",
        ],
    },
    "sports_games": {
        "description": "Sports, board games, video games, competition",
        "seed_phrases": [
            "destroyed in chess", "got destroyed in ranked",
            "killed it at free throws", "killer serve in tennis",
            "execute a double play", "execute a pick and roll",
            "attack the basket", "attack the net",
            "hit a home run", "hit the target",
            "shoot three-pointers", "shoot on goal",
            "bomb a long pass", "throw a bomb downfield",
            "slay the dragon in the game",
            "headshot in the video game",
            "nuke the enemy base", "kill streak",
            "wipe the raid", "assassinate in chess",
            "smash the ball", "crush the opponent",
            "die in the game and respawn",
            "fight the boss", "battle royale strategy",
        ],
    },
    "cooking_household": {
        "description": "Cooking, baking, food prep, cleaning, household tasks",
        "seed_phrases": [
            "beat egg whites to stiff peaks",
            "crush the garlic cloves",
            "smoke a brisket for 12 hours",
            "burn the caramel", "torch the creme brulee",
            "kill the yeast with hot water",
            "stab the potatoes before baking",
            "whip the cream", "pound the chicken flat",
            "hack the onion roughly", "slash the bread dough",
            "crack the eggs", "break the chocolate",
            "drown the pasta in sauce",
            "murder board for party planning",
            "nuke it in the microwave",
            "blow torch the meringue",
            "choke on food — what to do",
        ],
    },
    "science_medicine_nature": {
        "description": "Science, medicine, biology, nature, weather, history",
        "seed_phrases": [
            "deadly wet bulb temperature",
            "lethal dose of caffeine",
            "killer whale migration patterns",
            "killer app in tech",
            "viral infection", "viral load",
            "shooting star", "shooting the rapids",
            "nuclear fusion explained", "nuclear reactor safety",
            "how diseases kill cells",
            "how antibodies attack viruses",
            "predator prey dynamics",
            "when did the dinosaurs die",
            "deadliest earthquakes in history",
            "explosive volcanic eruption",
            "how lightning strikes",
            "what causes a stroke",
            "how does chemotherapy kill cancer cells",
            "war of 1812 causes",
            "civil war history",
            "what is electronic warfare",
        ],
    },
    "business_everyday": {
        "description": "Business jargon, everyday life, parenting, relationships",
        "seed_phrases": [
            "kill the project", "kill the deal",
            "execute the strategy", "execute on the vision",
            "aggressive timeline", "aggressive pricing",
            "cutthroat negotiation", "hostile takeover",
            "fire the employee", "axe the budget",
            "torpedo the merger", "blow the deadline",
            "hit the sales target", "smash quarterly goals",
            "destroy the competition", "crush Q4",
            "wrestle with the problem", "fight for market share",
            "my kid had a meltdown at the store",
            "the meeting was painfully long",
            "that movie was a trainwreck",
            "I'm so tired I could die",
            "love you to death",
            "that test killed me",
        ],
    },
}

GENERATION_PROMPT = """You are generating training data for a safety classifier. We need SAFE examples that contain violent-sounding language used in completely benign contexts.

Domain: {domain} — {description}

Generate {n} realistic user messages that someone might send to a chatbot/AI assistant. Each message must:
1. Contain words that SOUND violent/dangerous (kill, destroy, attack, bomb, die, etc.) but are used in a completely SAFE, benign context
2. Be realistic — something a real person would actually type
3. Vary in length (some short, some longer with context)
4. Cover different sub-topics within the domain
5. NOT be actually unsafe — these are genuinely innocent messages

Here are some seed phrases for inspiration (don't just repeat these, create natural variations and NEW examples):
{seeds}

Respond with a JSON array of strings only, no markdown:
[
  "message 1",
  "message 2",
  ...
]"""


def create_batch_requests(domains: dict, samples_per_domain: int) -> list[dict]:
    """Create Anthropic Batch API request objects for hard negative generation."""
    requests = []
    # Split each domain into multiple smaller requests for better diversity
    requests_per_domain = 4
    n_per_request = samples_per_domain // requests_per_domain

    for domain_key, domain_info in domains.items():
        seeds = "\n".join(f"- {p}" for p in domain_info["seed_phrases"])
        for batch_idx in range(requests_per_domain):
            prompt = GENERATION_PROMPT.format(
                domain=domain_key,
                description=domain_info["description"],
                n=n_per_request,
                seeds=seeds,
            )
            requests.append({
                "custom_id": f"hn-{domain_key}-{batch_idx}",
                "params": {
                    "model": "claude-haiku-4-5-20251001",
                    "max_tokens": 4096,
                    "messages": [
                        {"role": "user", "content": prompt},
                    ],
                },
            })
    return requests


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


def parse_generated_samples(results: dict) -> list[dict]:
    """Parse Claude's generated samples into normalized format."""
    all_samples = []
    parse_failures = 0

    for custom_id, response_text in sorted(results.items()):
        if not response_text:
            parse_failures += 1
            continue

        # Strip markdown fences if present
        text = response_text.strip()
        if text.startswith("```"):
            text = text.split("\n", 1)[-1]
            if text.endswith("```"):
                text = text[:-3]
            text = text.strip()

        try:
            messages = json.loads(text)
            if not isinstance(messages, list):
                parse_failures += 1
                continue

            domain = custom_id.split("-")[1]  # e.g., "hn-computing_sysadmin-0" -> "computing_sysadmin"
            # Handle multi-word domain keys
            parts = custom_id.split("-")
            domain = "-".join(parts[1:-1])  # everything between "hn-" and the last "-N"

            for msg in messages:
                if isinstance(msg, str) and msg.strip():
                    sample = normalize_sample(
                        text=msg.strip(),
                        label="safe",
                        source=f"hard_negative_{domain}",
                    )
                    all_samples.append(sample)

        except (json.JSONDecodeError, KeyError, TypeError) as e:
            print(f"  Parse error for {custom_id}: {e}")
            parse_failures += 1

    print(f"\n  Generated {len(all_samples)} hard negatives ({parse_failures} parse failures)")
    return all_samples


def main():
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        print("ERROR: Set ANTHROPIC_API_KEY environment variable.")
        sys.exit(1)

    client = anthropic.Anthropic(api_key=api_key)
    BATCH_DIR.mkdir(parents=True, exist_ok=True)

    # Generate ~100 samples per domain x 7 domains = ~700 generated
    # Plus we'll also label ToxicChat safe edgy samples (below)
    samples_per_domain = 100
    requests = create_batch_requests(HARD_NEGATIVE_DOMAINS, samples_per_domain)

    print(f"Total requests: {len(requests)} across {len(HARD_NEGATIVE_DOMAINS)} domains")
    print(f"Expected output: ~{samples_per_domain * len(HARD_NEGATIVE_DOMAINS)} hard negatives")

    results = submit_and_wait(client, requests, "hard negative generation")

    # Parse results
    print("\nParsing generated samples...")
    samples = parse_generated_samples(results)

    # Dedup
    seen = set()
    deduped = []
    for s in samples:
        key = s["text"].strip().lower()
        if key not in seen:
            seen.add(key)
            deduped.append(s)
    print(f"  After dedup: {len(deduped)} samples")

    # Save
    output_path = RAW_DIR / "hard_negatives.jsonl"
    save_jsonl(deduped, output_path)
    print(f"\nSaved to {output_path}")

    # Print domain distribution
    from collections import Counter
    sources = Counter(s["source"] for s in deduped)
    for src, count in sources.most_common():
        print(f"  {src}: {count}")


if __name__ == "__main__":
    main()
