from __future__ import annotations

import base64
from pathlib import Path

import anthropic

MEDIA_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
}


def _media_type(path: Path) -> str:
    return MEDIA_TYPES.get(path.suffix.lower(), "image/png")


def describe_image(
    image_path: Path, prompt: str, model: str, max_tokens: int,
) -> tuple[str, int]:
    """Send an image to Claude for description. Returns (text, output_tokens)."""
    client = anthropic.Anthropic()
    image_data = base64.standard_b64encode(image_path.read_bytes()).decode("utf-8")

    message = client.messages.create(
        model=model,
        max_tokens=max_tokens,
        messages=[{
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": _media_type(image_path),
                        "data": image_data,
                    },
                },
                {"type": "text", "text": prompt},
            ],
        }],
    )
    return message.content[0].text, message.usage.output_tokens


def clean_text(
    text: str, context: str, model: str, max_tokens: int,
) -> tuple[str, int]:
    """Clean up OCR text using Claude. Returns (cleaned_text, output_tokens)."""
    client = anthropic.Anthropic()
    prompt = (
        "Clean up this OCR output. Fix obvious errors. Preserve meaning exactly.\n\n"
        f"Context:\n{context}\n\n"
        f"Text to clean:\n{text}"
    )

    message = client.messages.create(
        model=model,
        max_tokens=max_tokens,
        messages=[{"role": "user", "content": prompt}],
    )
    return message.content[0].text, message.usage.output_tokens
