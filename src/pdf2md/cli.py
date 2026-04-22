from __future__ import annotations

from pathlib import Path

import click
from dotenv import load_dotenv

from pdf2md import pipeline
from pdf2md.pipeline import ConvertOptions

load_dotenv()


@click.command()
@click.argument("input_pdf", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("-o", "--output", "output_dir", type=click.Path(path_type=Path), default=Path("./output"), help="Output directory")
@click.option("--no-llm", is_flag=True, default=False, help="Skip pass 2 entirely, marker-only")
@click.option("--llm-provider", type=click.Choice(["anthropic", "openai", "openrouter"]), default="anthropic", envvar="LLM_PROVIDER", show_envvar=True, help="LLM provider")
@click.option("--llm-model", type=str, default=None, envvar="LLM_MODEL", show_envvar=True, help="Model override")
@click.option("--confidence-threshold", type=float, default=0.60, help="Reprocess text below this score")
@click.option("--image-mode", type=click.Choice(["all", "data-only", "none"]), default="data-only", help="Image processing mode")
@click.option("--max-image-tokens", type=int, default=1024, help="Max output tokens per image call")
@click.option("--concurrency", "max_concurrency", type=int, default=8, help="Max concurrent LLM calls in the vision pass")
@click.option("--rpm", "requests_per_minute", type=int, default=None, help="Cap sustained LLM requests per minute (e.g. 50). Off by default.")
@click.option("--dry-run", is_flag=True, default=False, help="Show what would be sent to LLM, don't call")
@click.option("--verbose", is_flag=True, default=False, help="Log classification decisions and token usage")
def main(
    input_pdf: Path,
    output_dir: Path,
    no_llm: bool,
    llm_provider: str,
    llm_model: str | None,
    confidence_threshold: float,
    image_mode: str,
    max_image_tokens: int,
    max_concurrency: int,
    requests_per_minute: int | None,
    dry_run: bool,
    verbose: bool,
) -> None:
    """Convert a PDF to augmented markdown.

    pdf2md uses Marker for structural extraction and a vision LLM
    to extract content from charts, diagrams, and figures.
    """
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
