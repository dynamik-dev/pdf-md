from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

import click
from dotenv import load_dotenv

from pdf2md import pipeline, vision_first
from pdf2md.pipeline import ConvertOptions, DEFAULT_MODELS, PROVIDERS, API_KEY_ENV_VARS

load_dotenv()


@click.command()
@click.argument("input_pdf", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("-o", "--output", "output_dir", type=click.Path(path_type=Path), default=Path("./output"), help="Output directory")
@click.option("--backend", type=click.Choice(["marker", "vision"]), default="marker", envvar="PDF2MD_BACKEND", show_envvar=True, help="Pipeline backend: 'marker' (OCR + per-image vision) or 'vision' (rasterize + per-page vision)")
@click.option("--no-llm", is_flag=True, default=False, help="[marker] Skip vision pass, marker-only")
@click.option("--llm-provider", type=click.Choice(["anthropic", "openai", "openrouter"]), default="anthropic", envvar="LLM_PROVIDER", show_envvar=True, help="LLM provider")
@click.option("--llm-model", type=str, default=None, envvar="LLM_MODEL", show_envvar=True, help="Model override")
@click.option("--confidence-threshold", type=float, default=0.60, help="[marker] Reprocess text below this score")
@click.option("--image-mode", type=click.Choice(["all", "data-only", "none"]), default="data-only", help="[marker] Image processing mode")
@click.option("--max-image-tokens", type=int, default=1024, help="[marker] Max output tokens per image call")
@click.option("--max-page-tokens", type=int, default=4096, help="[vision] Max output tokens per page call")
@click.option("--dpi", type=int, default=200, help="[vision] Rasterization DPI")
@click.option("--rasterize-workers", type=int, default=4, help="[vision] Rasterization thread-pool workers")
@click.option("--cleanup/--no-cleanup", default=False, help="[vision] Run a document-wide cleanup pass after per-page extraction")
@click.option("--cleanup-model", type=str, default=None, help="[vision] Model for the cleanup pass (defaults to --llm-model)")
@click.option("--concurrency", "max_concurrency", type=int, default=16, help="Max concurrent LLM calls")
@click.option("--rpm", "requests_per_minute", type=int, default=None, help="Cap sustained LLM requests per minute")
@click.option("--dry-run", is_flag=True, default=False, help="[marker] Show what would be sent to LLM, don't call")
@click.option("--verbose", is_flag=True, default=False, help="Log per-page / per-image progress")
def main(
    input_pdf: Path,
    output_dir: Path,
    backend: str,
    no_llm: bool,
    llm_provider: str,
    llm_model: str | None,
    confidence_threshold: float,
    image_mode: str,
    max_image_tokens: int,
    max_page_tokens: int,
    dpi: int,
    rasterize_workers: int,
    cleanup: bool,
    cleanup_model: str | None,
    max_concurrency: int,
    requests_per_minute: int | None,
    dry_run: bool,
    verbose: bool,
) -> None:
    """Convert a PDF to markdown.

    Two backends:
      marker — OCR + layout via Marker, then per-image vision LLM captions
      vision — rasterize each page, send to vision LLM for full-page markdown
    """
    if backend == "marker":
        _run_marker(
            input_pdf, output_dir, no_llm, llm_provider, llm_model,
            confidence_threshold, image_mode, max_image_tokens,
            max_concurrency, requests_per_minute, dry_run, verbose,
        )
    else:
        _run_vision(
            input_pdf, output_dir, llm_provider, llm_model,
            max_page_tokens, dpi, rasterize_workers,
            cleanup, cleanup_model,
            max_concurrency, requests_per_minute, verbose,
        )


def _run_marker(
    input_pdf, output_dir, no_llm, llm_provider, llm_model,
    confidence_threshold, image_mode, max_image_tokens,
    max_concurrency, requests_per_minute, dry_run, verbose,
) -> None:
    opts = ConvertOptions(
        no_llm=no_llm,
        llm_provider=llm_provider,
        llm_model=llm_model,
        confidence_threshold=confidence_threshold,
        image_mode=image_mode,
        max_image_tokens=max_image_tokens,
        dry_run=dry_run,
        verbose=verbose,
        max_concurrency=max_concurrency,
        requests_per_minute=requests_per_minute,
    )

    doc = pipeline.convert(input_pdf, output_dir, opts)

    click.echo(f"Output written to {output_dir}/")
    if doc.images:
        classified = {}
        for img in doc.images:
            classified[img.category] = classified.get(img.category, 0) + 1
        click.echo(f"Images: {classified}")
    if doc.metadata.get("llm_calls"):
        tokens = doc.metadata.get("total_tokens", {})
        click.echo(f"LLM calls: {doc.metadata['llm_calls']}, tokens: {tokens.get('output', 0)} output")


def _run_vision(
    input_pdf, output_dir, llm_provider, llm_model,
    max_page_tokens, dpi, rasterize_workers,
    cleanup, cleanup_model,
    max_concurrency, requests_per_minute, verbose,
) -> None:
    if verbose:
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    env_var = API_KEY_ENV_VARS.get(llm_provider)
    if env_var and not os.environ.get(env_var):
        click.echo(f"Error: {env_var} is required for provider '{llm_provider}'.", err=True)
        sys.exit(1)

    provider = PROVIDERS[llm_provider]
    if not hasattr(provider, "describe_page"):
        click.echo(f"Error: provider '{llm_provider}' does not yet support vision-first backend.", err=True)
        sys.exit(1)

    model = llm_model or DEFAULT_MODELS.get(llm_provider)
    opts = vision_first.VisionFirstOptions(
        model=model,
        max_page_tokens=max_page_tokens,
        dpi=dpi,
        rasterize_workers=rasterize_workers,
        vision_concurrency=max_concurrency,
        requests_per_minute=requests_per_minute,
        verbose=verbose,
        cleanup=cleanup,
        cleanup_model=cleanup_model,
    )

    stats = vision_first.convert(input_pdf, output_dir, provider, opts)

    click.echo(f"Output written to {output_dir}/")
    click.echo(
        f"Pages: {stats.pages_done}/{stats.pages_total} "
        f"(cached: {stats.pages_skipped}, errors: {len(stats.errors)})",
    )
    click.echo(
        f"LLM calls: {stats.llm_calls}, "
        f"tokens: {stats.input_tokens} in / {stats.output_tokens} out",
    )
