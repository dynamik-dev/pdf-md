from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass
from types import ModuleType

from pdf2md.models import Document, ImageInfo

logger = logging.getLogger(__name__)

DATA_BEARING_PROMPT = (
    "Extract the informational content of this image into markdown.\n"
    "- Charts/graphs: markdown table of the underlying data + one-line summary\n"
    "- Diagrams/flowcharts: structured text description preserving all nodes and relationships\n"
    "- Tables (rasterized): markdown table\n"
    "- Schematics: labeled component list with relationships\n"
    "Respond with only the markdown. No preamble."
)

PHOTO_PROMPT = (
    "Write a brief alt-text description of this image in one sentence.\n"
    "Respond with only the alt-text. No preamble."
)

MAX_RETRIES = 3


@dataclass
class AugmentOptions:
    model: str = "claude-sonnet-4-20250514"
    max_image_tokens: int = 1024
    image_mode: str = "data-only"
    dry_run: bool = False
    confidence_threshold: float = 0.60
    max_concurrency: int = 8
    requests_per_minute: int | None = None


def augment(
    document: Document, provider: ModuleType, options: AugmentOptions,
) -> Document:
    """Augment document with LLM-extracted image content."""
    targets: list[tuple[ImageInfo, str]] = []
    for img in document.images:
        if img.category == "decorative":
            continue
        if options.image_mode == "data-only" and img.category == "photo":
            continue
        prompt = DATA_BEARING_PROMPT if img.category == "data-bearing" else PHOTO_PROMPT
        targets.append((img, prompt))

    if options.dry_run:
        for img, prompt in targets:
            print(f"[dry-run] Would send {img.path.name} to LLM")
            print(f"  Category: {img.category}")
            print(f"  Prompt: {prompt[:80]}...")
            print(f"  Model: {options.model}")
            print(f"  Max tokens: {options.max_image_tokens}")
            print()
        return document

    errors: list[dict] = []
    results = asyncio.run(_run_concurrent(provider, targets, options, errors))

    total_output_tokens = 0
    llm_calls = 0
    for (img, _prompt), (text, tokens) in zip(targets, results):
        if text is not None:
            img.extracted_content = text
            img.tokens_used = tokens
            total_output_tokens += tokens
            llm_calls += 1

    document.metadata.setdefault("errors", []).extend(errors)
    document.metadata["llm_calls"] = document.metadata.get("llm_calls", 0) + llm_calls
    document.metadata.setdefault("total_tokens", {"input": 0, "output": 0})
    document.metadata["total_tokens"]["output"] += total_output_tokens

    return document


async def _run_concurrent(
    provider: ModuleType,
    targets: list[tuple[ImageInfo, str]],
    options: AugmentOptions,
    errors: list[dict],
) -> list[tuple[str | None, int]]:
    concurrency = max(1, options.max_concurrency)
    semaphore = asyncio.Semaphore(concurrency)
    limiter = _RateLimiter(options.requests_per_minute)

    async def _one(img: ImageInfo, prompt: str) -> tuple[str | None, int]:
        async with semaphore:
            await limiter.acquire()
            return await asyncio.to_thread(
                _call_with_retry, provider, img, prompt, options, errors,
            )

    return await asyncio.gather(*(_one(img, prompt) for img, prompt in targets))


class _RateLimiter:
    """Minimum-interval throttle. At N rpm, dispatches are spaced >= 60/N seconds apart."""

    def __init__(self, rpm: int | None) -> None:
        self.min_interval = 60.0 / rpm if rpm and rpm > 0 else 0.0
        self._next_available = 0.0
        self._lock = asyncio.Lock()

    async def acquire(self) -> None:
        if self.min_interval <= 0:
            return
        async with self._lock:
            loop = asyncio.get_running_loop()
            now = loop.time()
            wait = self._next_available - now
            if wait > 0:
                await asyncio.sleep(wait)
                now = loop.time()
            self._next_available = now + self.min_interval


def _call_with_retry(
    provider: ModuleType,
    img: ImageInfo,
    prompt: str,
    options: AugmentOptions,
    errors: list[dict],
) -> tuple[str | None, int]:
    """Call provider with exponential backoff retry."""
    for attempt in range(MAX_RETRIES):
        try:
            return provider.describe_image(
                image_path=img.path,
                prompt=prompt,
                model=options.model,
                max_tokens=options.max_image_tokens,
            )
        except Exception as e:  # noqa: BLE001 - provider SDKs raise varied exception types; retry wrapper must catch all
            wait = 2 ** attempt
            logger.warning(
                "LLM call failed for %s (attempt %d/%d): %s",
                img.path.name, attempt + 1, MAX_RETRIES, e,
            )
            if attempt < MAX_RETRIES - 1:
                time.sleep(wait)

    errors.append({
        "image": str(img.path),
        "error": f"Failed after {MAX_RETRIES} attempts",
    })
    return None, 0
