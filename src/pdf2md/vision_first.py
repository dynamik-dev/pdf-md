from __future__ import annotations

import asyncio
import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType

from pdf2md import rasterize

logger = logging.getLogger(__name__)

PAGE_PROMPT = (
    "Convert this page to clean GitHub-flavored Markdown. "
    "Preserve headings, lists, tables, and reading order. "
    "For any figures or diagrams, emit an image placeholder of the form "
    "`![<concise alt text describing the figure>](figure)` inline at the correct position. "
    "Do not invent content. If the page is blank, output nothing. "
    "Return only the Markdown, no commentary."
)

SENTINEL = None  # pushed into the queue to signal rasterizer is done

MAX_RETRIES = 3


@dataclass
class VisionFirstOptions:
    model: str
    max_page_tokens: int = 4096
    dpi: int = 200
    rasterize_workers: int = 4
    vision_concurrency: int = 16
    requests_per_minute: int | None = None
    verbose: bool = False


@dataclass
class RunStats:
    pages_total: int = 0
    pages_done: int = 0
    pages_skipped: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    llm_calls: int = 0
    errors: list[dict] = field(default_factory=list)


def convert(
    pdf_path: Path, output_dir: Path, provider: ModuleType, options: VisionFirstOptions,
) -> RunStats:
    """Run the vision-first pipeline. Returns aggregated stats."""
    output_dir.mkdir(parents=True, exist_ok=True)
    pages_dir = output_dir / "pages"
    pages_dir.mkdir(exist_ok=True)

    n = rasterize.page_count(pdf_path)
    stats = RunStats(pages_total=n)

    start = time.monotonic()
    asyncio.run(_run(pdf_path, pages_dir, provider, options, stats))
    elapsed = time.monotonic() - start

    _merge(pages_dir, output_dir / "document.md")
    _write_metadata(output_dir, stats, options, elapsed)
    return stats


async def _run(
    pdf_path: Path,
    pages_dir: Path,
    provider: ModuleType,
    options: VisionFirstOptions,
    stats: RunStats,
) -> None:
    queue: asyncio.Queue[int | None] = asyncio.Queue(maxsize=options.vision_concurrency * 2)

    rasterizer = asyncio.create_task(
        _rasterizer_stage(pdf_path, pages_dir, options, stats, queue),
    )

    limiter = _RateLimiter(options.requests_per_minute)
    sem = asyncio.Semaphore(options.vision_concurrency)
    workers = [
        asyncio.create_task(
            _vision_worker(queue, pages_dir, provider, options, stats, sem, limiter),
        )
        for _ in range(options.vision_concurrency)
    ]

    await rasterizer
    for _ in workers:
        await queue.put(SENTINEL)
    await asyncio.gather(*workers)


async def _rasterizer_stage(
    pdf_path: Path,
    pages_dir: Path,
    options: VisionFirstOptions,
    stats: RunStats,
    queue: asyncio.Queue[int | None],
) -> None:
    sem = asyncio.Semaphore(options.rasterize_workers)

    async def one(i: int) -> None:
        async with sem:
            page_dir = pages_dir / f"{i:04d}"
            png = page_dir / "page.png"
            if not png.exists():
                await asyncio.to_thread(rasterize.rasterize_page, pdf_path, i, png, options.dpi)
            await queue.put(i)

    await asyncio.gather(*(one(i) for i in range(stats.pages_total)))


async def _vision_worker(
    queue: asyncio.Queue[int | None],
    pages_dir: Path,
    provider: ModuleType,
    options: VisionFirstOptions,
    stats: RunStats,
    sem: asyncio.Semaphore,
    limiter: "_RateLimiter",
) -> None:
    while True:
        i = await queue.get()
        if i is SENTINEL:
            return

        page_dir = pages_dir / f"{i:04d}"
        md_path = page_dir / "markdown.md"
        if md_path.exists() and md_path.stat().st_size > 0:
            stats.pages_skipped += 1
            stats.pages_done += 1
            if options.verbose:
                logger.info("skip page %d (cached)", i)
            continue

        async with sem:
            await limiter.acquire()
            result = await asyncio.to_thread(
                _call_page_with_retry, provider, page_dir / "page.png", options,
            )

        if result is None:
            stats.errors.append({"page": i, "error": "failed after retries"})
            stats.pages_done += 1
            continue

        markdown, in_tok, out_tok = result
        md_path.write_text(markdown or "")
        (page_dir / "usage.json").write_text(
            json.dumps({"input_tokens": in_tok, "output_tokens": out_tok}),
        )
        stats.input_tokens += in_tok
        stats.output_tokens += out_tok
        stats.llm_calls += 1
        stats.pages_done += 1
        if options.verbose:
            logger.info(
                "page %d done (%d in / %d out) [%d/%d]",
                i, in_tok, out_tok, stats.pages_done, stats.pages_total,
            )


def _call_page_with_retry(
    provider: ModuleType, image_path: Path, options: VisionFirstOptions,
) -> tuple[str, int, int] | None:
    for attempt in range(MAX_RETRIES):
        try:
            return provider.describe_page(
                image_path=image_path,
                prompt=PAGE_PROMPT,
                model=options.model,
                max_tokens=options.max_page_tokens,
            )
        except Exception as e:  # noqa: BLE001 - provider SDKs raise varied exceptions
            logger.warning(
                "vision call failed for %s (attempt %d/%d): %s",
                image_path.name, attempt + 1, MAX_RETRIES, e,
            )
            if attempt < MAX_RETRIES - 1:
                time.sleep(2 ** attempt)
    return None


class _RateLimiter:
    """Minimum-interval throttle shared across async workers."""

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


def _merge(pages_dir: Path, out_path: Path) -> None:
    page_dirs = sorted(p for p in pages_dir.iterdir() if p.is_dir())
    chunks = []
    for d in page_dirs:
        md = d / "markdown.md"
        if md.exists():
            chunks.append(md.read_text().rstrip())
    out_path.write_text("\n\n".join(chunks) + "\n")


def _write_metadata(
    output_dir: Path, stats: RunStats, options: VisionFirstOptions, elapsed: float,
) -> None:
    meta = {
        "backend": "vision-first",
        "model": options.model,
        "dpi": options.dpi,
        "pages_total": stats.pages_total,
        "pages_done": stats.pages_done,
        "pages_skipped_cached": stats.pages_skipped,
        "llm_calls": stats.llm_calls,
        "total_tokens": {"input": stats.input_tokens, "output": stats.output_tokens},
        "errors": stats.errors,
        "elapsed_seconds": round(elapsed, 1),
        "vision_concurrency": options.vision_concurrency,
        "requests_per_minute": options.requests_per_minute,
    }
    (output_dir / "metadata.json").write_text(json.dumps(meta, indent=2))
