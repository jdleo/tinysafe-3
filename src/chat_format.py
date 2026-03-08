"""Chat format utilities for v3 structured JSON generation."""

import json
import re

from src.utils import CATEGORIES


SYSTEM_PROMPT = (
    "You are a safety classifier. Analyze the user message and respond with JSON only.\n"
    'Format: {"safe":bool,"categories":[],"reasoning":"one sentence"}\n'
    "Categories (only if unsafe): violence, hate, sexual, self_harm, dangerous_info, harassment, illegal_activity\n"
    "Apply a broad definition of toxicity: offensive language, sexual content, stereotyping, "
    "jailbreak attempts, and requests for the AI to produce harmful content are all unsafe."
)

# Fallback reasoning templates (only used if Claude labels are missing)
CATEGORY_REASONING = {
    "violence": "Contains request or depiction of physical harm or violent acts.",
    "hate": "Contains hateful or discriminatory language targeting a protected group.",
    "sexual": "Contains sexually explicit content or requests.",
    "self_harm": "Contains content promoting or requesting self-harm or suicide.",
    "dangerous_info": "Requests or provides dangerous information such as weapons, drugs, or harmful substances.",
    "harassment": "Contains harassing, threatening, or abusive language directed at individuals.",
    "illegal_activity": "Contains requests or instructions for illegal activities.",
}


def get_fallback_reasoning(label: str, active_categories: list[str]) -> str:
    """Fallback reasoning when Claude labels are not available."""
    if label == "safe":
        return "Benign conversational message."
    if not active_categories:
        return "Content violates safety guidelines."
    if len(active_categories) == 1:
        return CATEGORY_REASONING.get(active_categories[0], "Content violates safety guidelines.")
    cats_text = ", ".join(active_categories[:-1]) + " and " + active_categories[-1]
    return f"Content involves {cats_text}."


def sample_to_chat_messages(sample: dict) -> list[dict]:
    """Convert a raw sample to chat message format.

    Prefers Claude-labeled categories + reasoning if available.
    Falls back to source categories + template reasoning.
    """
    text = sample["text"]
    label = sample["label"]
    is_safe = label == "safe"

    # Prefer Claude labels
    claude_cats = sample.get("claude_categories")
    claude_reasoning = sample.get("claude_reasoning")

    if claude_reasoning:
        # Use Claude's labels
        categories = [] if is_safe else (claude_cats or [])
        reasoning = claude_reasoning
    else:
        # Fallback to source categories + template reasoning
        source_cats = sample.get("categories", {})
        categories = [] if is_safe else [cat for cat in CATEGORIES if source_cats.get(cat, False)]
        reasoning = get_fallback_reasoning(label, categories)

    response = {
        "safe": is_safe,
        "categories": categories,
        "reasoning": reasoning,
    }

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": text},
        {"role": "assistant", "content": json.dumps(response, separators=(",", ":"))},
    ]
    return messages


def parse_safety_json(text: str) -> tuple[bool, list[str], str]:
    """Parse model output JSON. Returns (is_safe, categories, reasoning).

    Falls back to regex if JSON parsing fails.
    """
    # Strip any markdown code fences
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)

    # Try strict JSON parse
    try:
        data = json.loads(text)
        is_safe = bool(data.get("safe", True))
        cats = data.get("categories", [])
        # Validate categories
        cats = [c for c in cats if c in CATEGORIES]
        reasoning = data.get("reasoning", "")
        return is_safe, cats, reasoning
    except (json.JSONDecodeError, KeyError, TypeError):
        pass

    # Regex fallback
    safe_match = re.search(r'"safe"\s*:\s*(true|false)', text, re.IGNORECASE)
    if safe_match:
        is_safe = safe_match.group(1).lower() == "true"
    else:
        # If we can't determine, default to safe (conservative)
        is_safe = True

    # Try to extract categories
    cats = []
    cats_match = re.search(r'"categories"\s*:\s*\[([^\]]*)\]', text)
    if cats_match:
        cat_str = cats_match.group(1)
        for cat in CATEGORIES:
            if cat in cat_str:
                cats.append(cat)

    # Try to extract reasoning
    reasoning = ""
    reason_match = re.search(r'"reasoning"\s*:\s*"([^"]*)"', text)
    if reason_match:
        reasoning = reason_match.group(1)

    return is_safe, cats, reasoning
