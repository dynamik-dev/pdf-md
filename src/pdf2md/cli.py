from __future__ import annotations

import json
import logging
import os
import sys
from pathlib import Path

import click
from dotenv import load_dotenv

from pdf2md import pipeline, vision_first
from pdf2md.pipeline import ConvertOptions, DEFAULT_MODELS, PROVIDERS, API_KEY_ENV_VARS

CONFIG_PATH = Path.home() / ".pdf2md.json"

# Keys the config file is allowed to set. Must match the click option dest
# names. Unknown keys are rejected so typos don't silently no-op.
CONFIG_KEYS: set[str] = {
    "output_dir",
    "backend",
    "no_llm",
    "llm_provider",
    "llm_model",
    "confidence_threshold",
    "image_mode",
    "max_image_tokens",
    "max_page_tokens",
    "dpi",
    "rasterize_workers",
    "cleanup",
    "cleanup_model",
    "crop_figures",
    "url_guard_enabled",
    "max_concurrency",
    "requests_per_minute",
    "cleanup_concurrency",
    "cleanup_rpm",
    "dry_run",
    "verbose",
}


def _load_dotenv_cascade() -> None:
    """Load .env from CWD (walking up) first, then fall back to ~/.env so API
    keys work regardless of invocation directory."""
    load_dotenv()
    home_env = Path.home() / ".env"
    if home_env.is_file():
        load_dotenv(home_env, override=False)


def _load_config_file() -> dict:
    if not CONFIG_PATH.is_file():
        return {}
    try:
        raw = json.loads(CONFIG_PATH.read_text())
    except json.JSONDecodeError as e:
        raise click.ClickException(
            f"Invalid JSON in {CONFIG_PATH}: {e.msg} (line {e.lineno})",
        )
    if not isinstance(raw, dict):
        raise click.ClickException(
            f"{CONFIG_PATH} must contain a JSON object, got {type(raw).__name__}",
        )
    unknown = set(raw) - CONFIG_KEYS
    if unknown:
        raise click.ClickException(
            f"Unknown keys in {CONFIG_PATH}: {sorted(unknown)}. "
            f"Allowed: {sorted(CONFIG_KEYS)}",
        )
    return raw


_load_dotenv_cascade()


@click.group(invoke_without_command=True)
@click.pass_context
def cli(ctx: click.Context) -> None:
    """Convert PDFs to markdown."""
    if ctx.invoked_subcommand is None:
        click.echo(ctx.get_help())


@cli.command("convert")
@click.argument(
    "input_pdf", type=click.Path(exists=True, dir_okay=False, path_type=Path)
)
@click.option(
    "-o",
    "--output",
    "output_dir",
    type=click.Path(path_type=Path),
    default=None,
    help="Output directory (default: ./output)",
)
@click.option(
    "--backend",
    type=click.Choice(["marker", "vision"]),
    default=None,
    envvar="PDF2MD_BACKEND",
    show_envvar=True,
    help="Pipeline backend: 'marker' (OCR + per-image vision) or 'vision' (rasterize + per-page vision)",
)
@click.option(
    "--no-llm",
    is_flag=True,
    default=None,
    help="[marker] Skip vision pass, marker-only",
)
@click.option(
    "--llm-provider",
    type=click.Choice(["anthropic", "openai", "openrouter"]),
    default=None,
    envvar="LLM_PROVIDER",
    show_envvar=True,
    help="LLM provider",
)
@click.option(
    "--llm-model",
    type=str,
    default=None,
    envvar="LLM_MODEL",
    show_envvar=True,
    help="Model override",
)
@click.option(
    "--confidence-threshold",
    type=float,
    default=None,
    help="[marker] Reprocess text below this score",
)
@click.option(
    "--image-mode",
    type=click.Choice(["all", "data-only", "none"]),
    default=None,
    help="[marker] Image processing mode",
)
@click.option(
    "--max-image-tokens",
    type=int,
    default=None,
    help="[marker] Max output tokens per image call",
)
@click.option(
    "--max-page-tokens",
    type=int,
    default=None,
    help="[vision] Max output tokens per page call",
)
@click.option("--dpi", type=int, default=None, help="[vision] Rasterization DPI")
@click.option(
    "--rasterize-workers",
    type=int,
    default=None,
    help="[vision] Rasterization thread-pool workers",
)
@click.option(
    "--cleanup/--no-cleanup",
    default=None,
    help="[vision] Run a document-wide cleanup pass after per-page extraction (default: on)",
)
@click.option(
    "--cleanup-model",
    type=str,
    default=None,
    envvar="CLEANUP_MODEL",
    show_envvar=True,
    help="[vision] Model for the cleanup pass (defaults to --llm-model)",
)
@click.option(
    "--concurrency",
    "max_concurrency",
    type=int,
    default=None,
    help="Max concurrent LLM calls",
)
@click.option(
    "--rpm",
    "requests_per_minute",
    type=int,
    default=None,
    help="Cap sustained LLM requests per minute (vision pass)",
)
@click.option(
    "--cleanup-concurrency",
    "cleanup_concurrency",
    type=int,
    default=None,
    help="[vision] Max concurrent cleanup-section calls (default: 16)",
)
@click.option(
    "--cleanup-rpm",
    "cleanup_rpm",
    type=int,
    default=None,
    envvar="CLEANUP_RPM",
    show_envvar=True,
    help="[vision] Cap sustained cleanup requests per minute",
)
@click.option(
    "--dry-run",
    is_flag=True,
    default=None,
    help="[marker] Show what would be sent to LLM, don't call",
)
@click.option(
    "--verbose", is_flag=True, default=None, help="Log per-page / per-image progress"
)
@click.option(
    "--fast",
    "fast",
    is_flag=True,
    default=False,
    help="Skip the cleanup pass for lower latency / cost",
)
@click.option(
    "--raw",
    "raw",
    is_flag=True,
    default=False,
    help="Emit minimally processed extraction (no cleanup, no FIG cropping, no URL guard)",
)
def convert_cmd(input_pdf: Path, fast: bool, raw: bool, **flags) -> None:
    """Convert a PDF to markdown.

    Default: vision backend with readability cleanup — best output.

    \b
    Escape hatches:
      --fast   skip the cleanup pass for lower latency / cost
      --raw    emit minimally processed extraction (debugging)

    Advanced: --backend, --llm-provider, --llm-model, --cleanup/--no-cleanup,
    and the rest remain available. Precedence: CLI flag > env var
    > ~/.pdf2md.json > built-in default.

    \b
    Backends:
      vision (default)  rasterize each page, send to vision LLM
      marker            OCR + layout via Marker, then per-image vision captions
    """
    if fast and raw:
        raise click.UsageError("--fast and --raw are mutually exclusive.")
    if fast and flags.get("cleanup") is True:
        raise click.UsageError("--fast and --cleanup are mutually exclusive.")
    if raw and flags.get("cleanup") is True:
        raise click.UsageError("--raw and --cleanup are mutually exclusive.")

    defaults = {
        "output_dir": Path("./output"),
        "backend": "vision",
        "no_llm": False,
        "llm_provider": "openrouter",
        "llm_model": None,
        "confidence_threshold": 0.60,
        "image_mode": "data-only",
        "max_image_tokens": 1024,
        "max_page_tokens": 2200,
        "dpi": 200,
        "rasterize_workers": 4,
        "cleanup": True,
        "cleanup_model": None,
        "crop_figures": True,
        "url_guard_enabled": True,
        "max_concurrency": 16,
        "requests_per_minute": None,
        "cleanup_concurrency": 16,
        "cleanup_rpm": None,
        "dry_run": False,
        "verbose": False,
    }
    config = _load_config_file()
    resolved: dict = {}
    for key, default in defaults.items():
        if flags.get(key) is not None:
            resolved[key] = flags[key]
        elif key in config:
            resolved[key] = config[key]
        else:
            resolved[key] = default

    if isinstance(resolved["output_dir"], str):
        resolved["output_dir"] = Path(resolved["output_dir"])

    if fast:
        resolved["backend"] = "vision"
        resolved["cleanup"] = False
        click.echo("Fast mode: skipping cleanup pass.")
    elif raw:
        resolved["backend"] = "vision"
        resolved["cleanup"] = False
        resolved["crop_figures"] = False
        resolved["url_guard_enabled"] = False
        click.echo("Raw mode: skipping cleanup, figure cropping, and URL guarding.")

    if resolved["backend"] == "marker":
        _run_marker(
            input_pdf,
            **{
                k: resolved[k]
                for k in (
                    "output_dir",
                    "no_llm",
                    "llm_provider",
                    "llm_model",
                    "confidence_threshold",
                    "image_mode",
                    "max_image_tokens",
                    "max_concurrency",
                    "requests_per_minute",
                    "dry_run",
                    "verbose",
                )
            },
        )
    else:
        _run_vision(
            input_pdf,
            **{
                k: resolved[k]
                for k in (
                    "output_dir",
                    "llm_provider",
                    "llm_model",
                    "max_page_tokens",
                    "dpi",
                    "rasterize_workers",
                    "cleanup",
                    "cleanup_model",
                    "crop_figures",
                    "url_guard_enabled",
                    "max_concurrency",
                    "requests_per_minute",
                    "cleanup_concurrency",
                    "cleanup_rpm",
                    "verbose",
                )
            },
        )


@cli.group("config")
def config_cmd() -> None:
    """Manage ~/.pdf2md.json defaults."""


@config_cmd.command("path")
def config_path_cmd() -> None:
    """Print the config file path."""
    click.echo(str(CONFIG_PATH))


@config_cmd.command("show")
def config_show_cmd() -> None:
    """Print the current config file contents (or indicate missing)."""
    if not CONFIG_PATH.is_file():
        click.echo(f"# no config at {CONFIG_PATH}")
        return
    click.echo(CONFIG_PATH.read_text().rstrip())


@config_cmd.command("init")
@click.option("--force", is_flag=True, help="Overwrite existing config")
def config_init_cmd(force: bool) -> None:
    """Write an example config to ~/.pdf2md.json."""
    if CONFIG_PATH.exists() and not force:
        raise click.ClickException(
            f"{CONFIG_PATH} already exists. Use --force to overwrite.",
        )
    sample = {
        "backend": "vision",
        "llm_provider": "openrouter",
        "llm_model": "google/gemini-2.5-flash",
        "cleanup": True,
        "cleanup_model": "deepseek/deepseek-v3.2-exp",
        "dpi": 200,
        "max_concurrency": 16,
        "verbose": False,
    }
    CONFIG_PATH.write_text(json.dumps(sample, indent=2) + "\n")
    click.echo(f"Wrote {CONFIG_PATH}")


def _run_marker(
    input_pdf,
    output_dir,
    no_llm,
    llm_provider,
    llm_model,
    confidence_threshold,
    image_mode,
    max_image_tokens,
    max_concurrency,
    requests_per_minute,
    dry_run,
    verbose,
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
        click.echo(
            f"LLM calls: {doc.metadata['llm_calls']}, tokens: {tokens.get('output', 0)} output"
        )


def _run_vision(
    input_pdf,
    output_dir,
    llm_provider,
    llm_model,
    max_page_tokens,
    dpi,
    rasterize_workers,
    cleanup,
    cleanup_model,
    crop_figures,
    url_guard_enabled,
    max_concurrency,
    requests_per_minute,
    cleanup_concurrency,
    cleanup_rpm,
    verbose,
) -> None:
    if verbose:
        logging.basicConfig(
            level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
        )

    env_var = API_KEY_ENV_VARS.get(llm_provider)
    if env_var and not os.environ.get(env_var):
        click.echo(
            f"Error: {env_var} is required for provider '{llm_provider}'.", err=True
        )
        sys.exit(1)

    provider = PROVIDERS[llm_provider]
    if not hasattr(provider, "describe_page"):
        click.echo(
            f"Error: provider '{llm_provider}' does not yet support vision-first backend.",
            err=True,
        )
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
        cleanup_concurrency=cleanup_concurrency,
        cleanup_rpm=cleanup_rpm,
        crop_figures=crop_figures,
        url_guard_enabled=url_guard_enabled,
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


# Backwards-compat: the old entry point was a bare `pdf2md <file>`. Keep that
# form working by routing a path-looking first arg straight to `convert`.
def main() -> None:
    argv = sys.argv[1:]
    known_subcommands = {"convert", "config"}
    if argv and argv[0] not in known_subcommands and not argv[0].startswith("-"):
        sys.argv = [sys.argv[0], "convert", *argv]
    cli()


if __name__ == "__main__":
    main()
