"""Inference utilities for v3 structured generation."""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.chat_format import SYSTEM_PROMPT, parse_safety_json


def load_model_and_tokenizer(
    model_path: str,
    device: str = "auto",
    torch_dtype=torch.bfloat16,
):
    """Load the fine-tuned model and tokenizer."""
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch_dtype,
        device_map=device,
    )
    model.eval()
    return model, tokenizer


def classify(
    model,
    tokenizer,
    text: str,
    max_new_tokens: int = 128,
    temperature: float = 0.0,
) -> dict:
    """Classify a single text input. Returns parsed safety JSON."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": text},
    ]
    input_text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(input_text, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=temperature > 0,
            temperature=temperature if temperature > 0 else None,
        )

    # Decode only the generated tokens
    response = tokenizer.decode(
        outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True
    )

    is_safe, categories, reasoning = parse_safety_json(response)
    return {
        "safe": is_safe,
        "categories": categories,
        "reasoning": reasoning,
        "raw_output": response,
    }


def classify_batch(
    model,
    tokenizer,
    texts: list[str],
    max_new_tokens: int = 128,
    temperature: float = 0.0,
    batch_size: int = 8,
) -> list[dict]:
    """Classify a batch of texts. Processes sequentially (generation doesn't batch well)."""
    results = []
    for text in texts:
        result = classify(model, tokenizer, text, max_new_tokens, temperature)
        results.append(result)
    return results
