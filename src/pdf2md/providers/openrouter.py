from __future__ import annotations

import base64
import os
from pathlib import Path

import openai

BASE_URL = "https://openrouter.ai/api/v1"

MEDIA_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
}


def _media_type(path: Path) -> str:
    return MEDIA_TYPES.get(path.suffix.lower(), "image/png")


def _client() -> openai.OpenAI:
    return openai.OpenAI(
        api_key=os.environ.get("OPENROUTER_API_KEY"),
        base_url=BASE_URL,
    )


def describe_image(
    image_path: Path, prompt: str, model: str, max_tokens: int,
) -> tuple[str, int]:
    """Send an image to OpenRouter for description. Returns (text, output_tokens)."""
    image_data = base64.standard_b64encode(image_path.read_bytes()).decode("utf-8")
    data_url = f"data:{_media_type(image_path)};base64,{image_data}"

    response = _client().chat.completions.create(
        model=model,
        max_tokens=max_tokens,
        messages=[{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": data_url}},
                {"type": "text", "text": prompt},
            ],
        }],
    )
    return response.choices[0].message.content, response.usage.completion_tokens


def clean_text(
    text: str, context: str, model: str, max_tokens: int,
) -> tuple[str, int]:
    """Clean up OCR text using OpenRouter. Returns (cleaned_text, output_tokens)."""
    prompt = (
        "Clean up this OCR output. Fix obvious errors. Preserve meaning exactly.\n\n"
        f"Context:\n{context}\n\n"
        f"Text to clean:\n{text}"
    )

    response = _client().chat.completions.create(
        model=model,
        max_tokens=max_tokens,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.choices[0].message.content, response.usage.completion_tokens
