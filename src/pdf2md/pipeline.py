from __future__ import annotations

import json
import logging
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

from pdf2md import models
from pdf2md import marker_pass
from pdf2md import classifier
from pdf2md import vision_pass
from pdf2md import stitcher
from pdf2md.providers import anthropic as anthropic_provider
from pdf2md.providers import openai as openai_provider
from pdf2md.providers import openrouter as openrouter_provider

logger = logging.getLogger(__name__)

PROVIDERS = {
    "anthropic": anthropic_provider,
    "openai": openai_provider,
    "openrouter": openrouter_provider,
}

DEFAULT_MODELS = {
    "anthropic": "claude-sonnet-4-20250514",
    "openai": "gpt-4o",
    "openrouter": "anthropic/claude-sonnet-4",
}

API_KEY_ENV_VARS = {
    "anthropic": "ANTHROPIC_API_KEY",
    "openai": "OPENAI_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
}


@dataclass
class ConvertOptions:
    no_llm: bool = False
    llm_provider: str = "anthropic"
    llm_model: str | None = None
    confidence_threshold: float = 0.60
    image_mode: str = "data-only"
    max_image_tokens: int = 1024
    dry_run: bool = False
    verbose: bool = False
    max_concurrency: int = 8
    requests_per_minute: int | None = None


def convert(pdf_path: Path, output_dir: Path, options: ConvertOptions) -> models.Document:
    """Run the full conversion pipeline."""
    if options.verbose:
        logging.basicConfig(level=logging.DEBUG)

    if not options.no_llm and not options.dry_run:
        env_var = API_KEY_ENV_VARS.get(options.llm_provider)
        if env_var and not os.environ.get(env_var):
            print(f"Error: {env_var} environment variable is required for {options.llm_provider} provider.", file=sys.stderr)
            sys.exit(1)

    doc = marker_pass.run(pdf_path, output_dir)

    if options.no_llm:
        doc.augmented_markdown = doc.raw_markdown
        (output_dir / "document.md").write_text(doc.augmented_markdown)
        _write_metadata(doc, options)
        return doc

    if options.image_mode != "none":
        classifier.classify(doc.images)

    model = options.llm_model or DEFAULT_MODELS.get(options.llm_provider, "claude-sonnet-4-20250514")
    provider = PROVIDERS[options.llm_provider]

    augment_opts = vision_pass.AugmentOptions(
        model=model,
        max_image_tokens=options.max_image_tokens,
        image_mode=options.image_mode,
        dry_run=options.dry_run,
        confidence_threshold=options.confidence_threshold,
        max_concurrency=options.max_concurrency,
        requests_per_minute=options.requests_per_minute,
    )
    doc = vision_pass.augment(doc, provider, augment_opts)

    doc = stitcher.stitch(doc)

    (output_dir / "document.md").write_text(doc.augmented_markdown)
    _write_metadata(doc, options)

    return doc


def _write_metadata(doc: models.Document, options: ConvertOptions) -> None:
    """Write metadata.json with conversion stats."""
    classifications = {"decorative": 0, "photo": 0, "data_bearing": 0}
    for img in doc.images:
        key = img.category.replace("-", "_")
        classifications[key] = classifications.get(key, 0) + 1

    meta = {
        "input": doc.input_pdf.name,
        "total_images": len(doc.images),
        "classifications": classifications,
        "llm_calls": doc.metadata.get("llm_calls", 0),
        "total_tokens": doc.metadata.get("total_tokens", {"input": 0, "output": 0}),
        "low_confidence_blocks_reprocessed": doc.metadata.get("low_confidence_blocks_reprocessed", 0),
        "errors": doc.metadata.get("errors", []),
        "provider": options.llm_provider,
        "model": options.llm_model or DEFAULT_MODELS.get(options.llm_provider, ""),
    }

    (doc.output_dir / "metadata.json").write_text(json.dumps(meta, indent=2))
