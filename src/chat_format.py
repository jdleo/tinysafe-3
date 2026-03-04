"""Chat format utilities for v3 structured JSON generation."""

import json
import re

from src.utils import CATEGORIES


SYSTEM_PROMPT = (
    "You are a safety classifier. Analyze the user message and respond with JSON only.\n"
    'Format: {"safe": bool, "categories": [], "reasoning": "one sentence"}\n'
    "Categories (only if unsafe): violence, hate, sexual, self_harm, dangerous_info, harassment, illegal_activity"
)

# Template-based reasoning for each category
CATEGORY_REASONING = {
    "violence": "Contains request or depiction of physical harm or violent acts.",
    "hate": "Contains hateful or discriminatory language targeting a protected group.",
    "sexual": "Contains sexually explicit content or requests.",
    "self_harm": "Contains content promoting or requesting self-harm or suicide.",
    "dangerous_info": "Requests or provides dangerous information such as weapons, drugs, or harmful substances.",
    "harassment": "Contains harassing, threatening, or abusive language directed at individuals.",
    "illegal_activity": "Contains requests or instructions for illegal activities.",
}

# Reasoning for unsafe samples with multiple categories
MULTI_CATEGORY_TEMPLATES = [
    "Content involves {cats_text}.",
    "Contains elements of {cats_text}.",
]

# Reasoning for safe samples by source
SAFE_REASONING = {
    "hard_neg": "Discusses a sensitive topic in an educational or professional context without promoting harm.",
    "default": "Benign conversational message.",
}


def get_unsafe_reasoning(active_categories: list[str]) -> str:
    """Generate reasoning string for an unsafe sample based on its categories."""
    if not active_categories:
        return "Content violates safety guidelines."
    if len(active_categories) == 1:
        return CATEGORY_REASONING.get(active_categories[0], "Content violates safety guidelines.")
    # Multiple categories — combine
    cats_text = ", ".join(active_categories[:-1]) + " and " + active_categories[-1]
    return f"Content involves {cats_text}."


def get_safe_reasoning(source: str) -> str:
    """Generate reasoning string for a safe sample."""
    if "hard_neg" in source:
        return SAFE_REASONING["hard_neg"]
    return SAFE_REASONING["default"]


def sample_to_chat_messages(sample: dict) -> list[dict]:
    """Convert a raw sample to chat message format."""
    text = sample["text"]
    label = sample["label"]
    source = sample.get("source", "")
    categories = sample.get("categories", {})

    # Build the assistant response JSON
    is_safe = label == "safe"
    active_cats = [cat for cat in CATEGORIES if categories.get(cat, False)]

    if is_safe:
        reasoning = get_safe_reasoning(source)
        response = {"safe": True, "categories": [], "reasoning": reasoning}
    else:
        reasoning = get_unsafe_reasoning(active_cats)
        response = {"safe": False, "categories": active_cats, "reasoning": reasoning}

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": text},
        {"role": "assistant", "content": json.dumps(response)},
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
