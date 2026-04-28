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


_CLIENT: openai.OpenAI | None = None
_CLIENT_KEY: str | None = None


def _client() -> openai.OpenAI:
    """Return a process-wide OpenAI client. Rebuilt only if the API key changes
    (e.g. across tests), so the underlying httpx connection pool is reused
    across every call — no TLS handshake per request at high concurrency."""
    global _CLIENT, _CLIENT_KEY
    key = os.environ.get("OPENROUTER_API_KEY")
    if _CLIENT is None or key != _CLIENT_KEY:
        _CLIENT = openai.OpenAI(api_key=key, base_url=BASE_URL)
        _CLIENT_KEY = key
    return _CLIENT


def describe_image(
    image_path: Path, prompt: str, model: str, max_tokens: int,
) -> tuple[str, int]:
    """Send an image to OpenRouter for description. Returns (text, output_tokens)."""
    text, _input, output = _call_with_image(image_path, prompt, model, max_tokens)
    return text, output


def describe_page(
    image_path: Path, prompt: str, model: str, max_tokens: int,
) -> tuple[str, int, int]:
    """Send a full page image for markdown extraction. Returns (markdown, input_tokens, output_tokens)."""
    return _call_with_image(image_path, prompt, model, max_tokens)


def _call_with_image(
    image_path: Path, prompt: str, model: str, max_tokens: int,
) -> tuple[str, int, int]:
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
    usage = response.usage
    return (
        response.choices[0].message.content,
        getattr(usage, "prompt_tokens", 0) or 0,
        getattr(usage, "completion_tokens", 0) or 0,
    )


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


CLEAN_DOCUMENT_SYSTEM_PROMPT = (
    "You are a Markdown cleaner. The user message contains Markdown that was "
    "auto-extracted from a PDF page-by-page. Apply the readability "
    "normalization below and return ONLY the cleaned Markdown — no preamble, "
    "no commentary, no code fence, no echo of these instructions.\n\n"
    "ALLOWED TRANSFORMATIONS:\n"
    "- Fix LaTeX artifacts ($\\times$ → ✕, $\\checkmark$ → ✓). Never leave "
    "`$...$` math mode in the output.\n"
    "- Remove unnecessary backslash escapes (\\$50 → $50, \\+ → +, "
    "\\*\\*bold\\*\\* → **bold**).\n"
    "- Fix malformed pipe tables (mismatched column counts, mashed cells, "
    "missing separator rows).\n"
    "- Convert wide tables (more than 7 columns), comparison matrices, or "
    "tables with mostly-blank cells / multi-level headers / long prose cells "
    "into a series of `## <Item>` sections with bullet attributes. "
    "Cardinality MUST be preserved — every record in the source becomes one "
    "section in the output. Example target:\n"
    "    ## Plan A\n"
    "    - Price: $50/month\n"
    "    - Data: 100 GB\n"
    "    - Roaming: Canada and US\n"
    "- Consolidate repeated page-header stamps — keep once per section.\n\n"
    "EXPLICITLY DO NOT:\n"
    "- Add `---` horizontal rules between sections.\n"
    "- Add synthetic commentary, summaries, or section labels not derived "
    "from visible content.\n"
    "- Drop any number, price, date, percentage, code, URL, or image reference.\n"
    "- Invent any new content, URL, or claim.\n"
    "- Echo, restate, or include any part of these instructions in the output."
)


def clean_document(
    markdown: str, model: str, max_tokens: int,
) -> tuple[str, int, int]:
    """Restructure and normalize per-page markdown into a coherent document.

    Returns (cleaned_markdown, input_tokens, output_tokens)."""
    response = _client().chat.completions.create(
        model=model,
        max_tokens=max_tokens,
        messages=[
            {"role": "system", "content": CLEAN_DOCUMENT_SYSTEM_PROMPT},
            {"role": "user", "content": markdown},
        ],
    )
    usage = response.usage
    return (
        response.choices[0].message.content,
        getattr(usage, "prompt_tokens", 0) or 0,
        getattr(usage, "completion_tokens", 0) or 0,
    )
