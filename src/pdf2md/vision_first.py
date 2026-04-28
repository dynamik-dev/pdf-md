from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from types import ModuleType

from pdf2md import figure_crop, markdown_quality, rasterize, url_guard

logger = logging.getLogger(__name__)

PAGE_PROMPT = """Convert this PDF page to clean GitHub-flavored Markdown.

Rules — follow strictly:

1. FIGURES: For any meaningful image — photo, chart, diagram, screenshot,
   or a logo that identifies a brand/product/section the page references —
   emit:

       `![<concise alt text>](FIG:y1,x1,y2,x2)`

   where `y1,x1,y2,x2` are FOUR INTEGERS in the range 0..1000 describing
   the figure's bounding box on the page in normalized coordinates
   (Gemini-style: y_min, x_min, y_max, x_max, with the origin at the
   top-left). Pick a tight box around the figure.

   If you cannot estimate a bounding box, fall back to the literal form:

       `![<concise alt text>](figure)`

   Omit purely decorative chrome (page borders, spacer images, repeated
   stamps, ornamental logos that don't identify anything specific).

   For CHARTS: after the FIG/figure line, add a short bullet list
   capturing the labeled values (axes, series, numbers) when readable.
   For SCREENSHOTS: include the key visible text in the alt text, or
   as a brief bullet line below, when that text is the load-bearing
   content.
   Do NOT emit `FIG:` (or `figure`) for pages with no meaningful image
   — never invent a bounding box just to have one.

   The link target MUST be either `FIG:y1,x1,y2,x2` (four integers in
   0..1000) or the literal word `figure`. Never invent a URL, filename,
   or path. No exceptions.

2. TABLES: Use standard pipe tables. If the page has a dense grid with
   many columns (e.g. a plan-comparison table with 6+ plans and many
   attributes), break it into multiple smaller tables grouped by topic
   (e.g. one for "Plan Overview", one for "Roaming", one for "Pricing"),
   rather than one wide table with mismatched column counts. Every
   table's separator row MUST have the same column count as its header.

3. NO LATEX: Never emit math mode. Write plain characters — `✕` for
   cross, `✓` for check, `x` for multiplication — not `$\\times$`,
   `$\\checkmark$`, or any `$...$` construct.

4. NO FABRICATION: Do not invent URLs, phone numbers, dates, prices,
   or any content not visible on the page. If unsure, omit it.

5. MINIMAL ESCAPING: Write `$50` (not `\\$50`), `**bold**` (not
   `\\*\\*bold\\*\\*`), `5G+` (not `5G\\+`). Only escape when markdown
   would otherwise interpret the character.

6. HEADINGS: Visible heading text MUST be emitted as an ATX heading.
   Default to `##` for major sections and `###` for sub-sections.
   Reserve `#` for the document's main title — typically the cover page
   or a section that is unambiguously the top-level title of the whole
   document. Most pages have NO `#` heading. A page may have many
   `##`/`###` headings or none. If you are unsure between `#` and `##`,
   pick `##`. Do not invent a "Page N" or document-title heading that
   isn't visibly there. Do not promote a paragraph's first line to a
   heading — only treat text as a heading when its visual style (larger
   font, bold, distinct typography, section number prefix) clearly
   distinguishes it from body text.

7. READING ORDER: Multi-column layouts read left column top-to-bottom,
   then right column. Preserve the visual reading flow.

8. BLANK: If the page is blank or only contains decorative chrome,
   output nothing.

Return only the Markdown — no commentary, no preamble, no code fence."""

SENTINEL = None  # pushed into the queue to signal rasterizer is done

MAX_RETRIES = 3

# Status codes that indicate a permanent client-side problem (auth, billing,
# bad request, model not found). Retrying just burns wall time and — on a
# transient flake masquerading as 4xx — could amplify cost. 429 is excluded
# because rate-limit retries with backoff are the whole point.
_NON_RETRYABLE_STATUSES = frozenset({400, 401, 402, 403, 404})


@dataclass
class VisionFirstOptions:
    model: str
    max_page_tokens: int = 2200
    dpi: int = 200
    rasterize_workers: int = 4
    vision_concurrency: int = 16
    requests_per_minute: int | None = None
    verbose: bool = False
    cleanup: bool = False
    cleanup_model: str | None = None
    cleanup_max_tokens: int = 32000
    cleanup_concurrency: int = 16
    cleanup_rpm: int | None = None
    crop_figures: bool = True
    url_guard_enabled: bool = True


@dataclass
class RunStats:
    pages_total: int = 0
    pages_done: int = 0
    pages_skipped: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    llm_calls: int = 0
    errors: list[dict] = field(default_factory=list)
    cleanup_ran: bool = False
    cleanup_input_tokens: int = 0
    cleanup_output_tokens: int = 0
    cleanup_rejected: bool = False
    cleanup_rejection_reason: str | None = None
    cleanup_cardinality: dict | None = None
    cleanup_fig_leaks: int = 0
    hallucinated_urls: int = 0
    dropped_urls: int = 0
    figures_detected: int = 0
    figures_cropped: int = 0
    crop_failures: int = 0
    crop_errors: list[str] = field(default_factory=list)


def _crop_page(
    markdown: str,
    page_png: Path,
    images_dir: Path,
    page_index: int,
) -> tuple[str, figure_crop.CropReport]:
    return figure_crop.crop_page_figures(
        markdown=markdown,
        page_png=page_png,
        images_dir=images_dir,
        page_index=page_index,
    )


def convert(
    pdf_path: Path,
    output_dir: Path,
    provider: ModuleType,
    options: VisionFirstOptions,
) -> RunStats:
    """Run the vision-first pipeline. Returns aggregated stats."""
    output_dir.mkdir(parents=True, exist_ok=True)
    pages_dir = output_dir / "pages"
    pages_dir.mkdir(exist_ok=True)
    images_dir = output_dir / "images"

    n = rasterize.page_count(pdf_path)
    stats = RunStats(pages_total=n)

    start = time.monotonic()
    asyncio.run(_run(pdf_path, pages_dir, images_dir, provider, options, stats))

    raw_path = output_dir / "document.raw.md"
    _merge(pages_dir, raw_path)

    all_expected_urls = _collect_all_urls(pages_dir)

    final_path = output_dir / "document.md"
    if options.cleanup and hasattr(provider, "clean_document"):
        _run_cleanup(raw_path, final_path, provider, options, stats, all_expected_urls)
    else:
        final_path.write_text(raw_path.read_text())

    elapsed = time.monotonic() - start
    _write_metadata(output_dir, stats, options, elapsed)
    return stats


_TOP_LEVEL_HEADING_RE = re.compile(r"^# ", re.MULTILINE)


def _split_top_level_sections(markdown: str) -> list[str]:
    """Split markdown on top-level `# ` boundaries.

    Returns chunks each containing at most one top-level heading. Any
    preamble before the first heading is its own chunk."""
    matches = list(_TOP_LEVEL_HEADING_RE.finditer(markdown))
    if not matches:
        return [markdown] if markdown.strip() else []

    chunks: list[str] = []
    if matches[0].start() > 0:
        preamble = markdown[: matches[0].start()]
        if preamble.strip():
            chunks.append(preamble)

    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(markdown)
        chunks.append(markdown[m.start() : end])

    return chunks


async def _clean_sections(
    sections: list[str],
    provider: ModuleType,
    model: str,
    max_tokens: int,
    concurrency: int,
    rpm: int | None,
) -> list[tuple[str, int, int]]:
    sem = asyncio.Semaphore(concurrency)
    limiter = _RateLimiter(rpm)

    async def one(text: str) -> tuple[str, int, int]:
        async with sem:
            await limiter.acquire()
            return await asyncio.to_thread(
                provider.clean_document,
                markdown=text,
                model=model,
                max_tokens=max_tokens,
            )

    return await asyncio.gather(*[one(s) for s in sections])


def _run_cleanup(
    raw_path: Path,
    final_path: Path,
    provider: ModuleType,
    options: VisionFirstOptions,
    stats: RunStats,
    expected_urls: list[str],
) -> None:
    model = options.cleanup_model or options.model
    raw_markdown = raw_path.read_text()
    sections = _split_top_level_sections(raw_markdown)
    try:
        if len(sections) <= 1:
            logger.info("running cleanup pass with %s (single chunk)", model)
            cleaned, in_tok, out_tok = provider.clean_document(
                markdown=raw_markdown,
                model=model,
                max_tokens=options.cleanup_max_tokens,
            )
        else:
            logger.info(
                "running cleanup pass with %s (%d sections in parallel)",
                model,
                len(sections),
            )
            results = asyncio.run(
                _clean_sections(
                    sections,
                    provider,
                    model,
                    options.cleanup_max_tokens,
                    min(options.cleanup_concurrency, len(sections)),
                    options.cleanup_rpm,
                )
            )
            cleaned = "\n\n".join((r[0] or "").rstrip() for r in results) + "\n"
            in_tok = sum(r[1] for r in results)
            out_tok = sum(r[2] for r in results)

        stats.cleanup_ran = True
        stats.cleanup_input_tokens = in_tok
        stats.cleanup_output_tokens = out_tok

        guarded, url_report = url_guard.neutralize(cleaned or "", expected_urls)
        pre_audit = url_guard.audit(cleaned or "", expected_urls)
        stats.hallucinated_urls += len(pre_audit.extra)
        stats.dropped_urls += len(url_report.missing)
        (raw_path.parent / "cleanup_urls_report.json").write_text(
            json.dumps(
                {
                    "expected": url_report.expected,
                    "found_before_neutralize": pre_audit.found,
                    "hallucinated_neutralized": pre_audit.extra,
                    "missing_after_cleanup": url_report.missing,
                },
                indent=2,
            )
        )

        scrubbed, fig_leaks = figure_crop.scrub_fig_tokens(guarded)
        stats.cleanup_fig_leaks = fig_leaks

        defects = markdown_quality.detect_defects(scrubbed)
        malformed = [d for d in defects if d.kind == "malformed_table"]
        report = markdown_quality.cardinality_diff(raw_markdown, scrubbed)
        compact = _compact_cardinality(report)
        stats.cleanup_cardinality = compact
        (raw_path.parent / "cleanup_cardinality_report.json").write_text(
            json.dumps(asdict(report), indent=2)
        )

        if malformed:
            reason = f"malformed_table defect(s): {len(malformed)}"
            logger.warning("cleanup rejected — %s; keeping raw merge", reason)
            stats.cleanup_rejected = True
            stats.cleanup_rejection_reason = reason
            final_path.write_text(raw_markdown)
            return

        if not markdown_quality.is_acceptable(report):
            reason = "high-value cardinality drops: " + ", ".join(
                f"{name}={len(getattr(report, name).dropped)}"
                for name in (
                    "urls",
                    "currency",
                    "dates",
                    "percentages",
                    "codes",
                    "image_refs",
                )
                if getattr(report, name).dropped
            )
            logger.warning("cleanup rejected — %s; keeping raw merge", reason)
            stats.cleanup_rejected = True
            stats.cleanup_rejection_reason = reason
            final_path.write_text(raw_markdown)
            return

        final_path.write_text(scrubbed)
    except Exception as e:  # noqa: BLE001 - cleanup is best-effort; raw doc is preserved
        logger.warning("cleanup pass failed (%s) — keeping raw merge", e)
        stats.errors.append({"stage": "cleanup", "error": str(e)})
        final_path.write_text(raw_markdown)


def _compact_cardinality(report: markdown_quality.CardinalityReport) -> dict:
    high_value = ("urls", "currency", "dates", "percentages", "codes", "image_refs")
    all_cats = (
        "urls",
        "currency",
        "percentages",
        "dates",
        "phones",
        "emails",
        "codes",
        "numbers_with_units",
        "image_refs",
    )
    high_drops = sum(len(getattr(report, n).dropped) for n in high_value)
    high_adds = sum(len(getattr(report, n).added) for n in high_value)
    return {
        "high_value_drops": high_drops,
        "high_value_adds": high_adds,
        "categories": {
            name: {
                "dropped": len(getattr(report, name).dropped),
                "added": len(getattr(report, name).added),
            }
            for name in all_cats
        },
    }


def _collect_all_urls(pages_dir: Path) -> list[str]:
    urls: set[str] = set()
    for d in sorted(p for p in pages_dir.iterdir() if p.is_dir()):
        urls_path = d / "urls.json"
        if urls_path.exists():
            urls.update(json.loads(urls_path.read_text()))
    return sorted(urls)


async def _run(
    pdf_path: Path,
    pages_dir: Path,
    images_dir: Path,
    provider: ModuleType,
    options: VisionFirstOptions,
    stats: RunStats,
) -> None:
    queue: asyncio.Queue[int | None] = asyncio.Queue(
        maxsize=options.vision_concurrency * 2
    )

    rasterizer = asyncio.create_task(
        _rasterizer_stage(pdf_path, pages_dir, options, stats, queue),
    )

    limiter = _RateLimiter(options.requests_per_minute)
    sem = asyncio.Semaphore(options.vision_concurrency)
    workers = [
        asyncio.create_task(
            _vision_worker(
                queue,
                pages_dir,
                images_dir,
                provider,
                options,
                stats,
                sem,
                limiter,
            ),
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
            urls_path = page_dir / "urls.json"
            if not png.exists():
                await asyncio.to_thread(
                    rasterize.rasterize_page, pdf_path, i, png, options.dpi
                )
            if not urls_path.exists():
                urls = await asyncio.to_thread(rasterize.extract_page_urls, pdf_path, i)
                urls_path.write_text(json.dumps(urls, indent=2))
            await queue.put(i)

    await asyncio.gather(*(one(i) for i in range(stats.pages_total)))


async def _vision_worker(
    queue: asyncio.Queue[int | None],
    pages_dir: Path,
    images_dir: Path,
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
                _call_page_with_retry,
                provider,
                page_dir / "page.png",
                options,
            )

        if result is None:
            stats.errors.append({"page": i, "error": "failed after retries"})
            stats.pages_done += 1
            continue

        markdown, in_tok, out_tok = result

        expected_urls = json.loads((page_dir / "urls.json").read_text())

        if options.url_guard_enabled:
            pre_audit = url_guard.audit(markdown or "", expected_urls)
            guarded, report = url_guard.neutralize(markdown or "", expected_urls)
            (page_dir / "urls_report.json").write_text(
                json.dumps(
                    {
                        "expected": report.expected,
                        "found": report.found,
                        "missing": report.missing,
                        "hallucinated_neutralized": pre_audit.extra,
                        "hallucinated_count": len(pre_audit.extra),
                        "dropped_count": len(report.missing),
                    },
                    indent=2,
                )
            )
            stats.hallucinated_urls += len(pre_audit.extra)
            stats.dropped_urls += len(report.missing)
        else:
            guarded = markdown or ""
            report = None

        if options.crop_figures:
            cropped, crop_report = await asyncio.to_thread(
                _crop_page,
                guarded,
                page_dir / "page.png",
                images_dir,
                i,
            )
            (page_dir / "crop_report.json").write_text(
                json.dumps(
                    {
                        "detected": crop_report.detected,
                        "cropped": crop_report.cropped,
                        "failures": crop_report.failures,
                        "errors": crop_report.errors,
                    },
                    indent=2,
                )
            )
            stats.figures_detected += crop_report.detected
            stats.figures_cropped += crop_report.cropped
            stats.crop_failures += crop_report.failures
            stats.crop_errors.extend(crop_report.errors)
        else:
            # Even when figure cropping is disabled (e.g. --raw), strip raw
            # FIG: bbox tokens so the output renders. The model emits these
            # because the page prompt asks for them; without the crop pass
            # they'd otherwise leak into the markdown verbatim.
            cropped, _ = figure_crop.scrub_fig_tokens(guarded)

        md_path.write_text(cropped)
        (page_dir / "usage.json").write_text(
            json.dumps({"input_tokens": in_tok, "output_tokens": out_tok}),
        )
        stats.input_tokens += in_tok
        stats.output_tokens += out_tok
        stats.llm_calls += 1
        stats.pages_done += 1
        if options.verbose:
            if options.url_guard_enabled and report is not None:
                pre_audit = url_guard.audit(markdown or "", expected_urls)
                extra_note = (
                    f", {len(pre_audit.extra)} hallucinated URLs neutralized"
                    if pre_audit.extra
                    else ""
                )
                miss_note = (
                    f", {len(report.missing)} expected URL(s) missing"
                    if report.missing
                    else ""
                )
            else:
                extra_note = ""
                miss_note = ""
            logger.info(
                "page %d done (%d in / %d out)%s%s [%d/%d]",
                i,
                in_tok,
                out_tok,
                extra_note,
                miss_note,
                stats.pages_done,
                stats.pages_total,
            )


def _call_page_with_retry(
    provider: ModuleType,
    image_path: Path,
    options: VisionFirstOptions,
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
            status = getattr(e, "status_code", None)
            permanent = status in _NON_RETRYABLE_STATUSES
            logger.warning(
                "vision call failed for %s (attempt %d/%d)%s: %s",
                image_path.name,
                attempt + 1,
                MAX_RETRIES,
                f" [permanent {status}, not retrying]" if permanent else "",
                e,
            )
            if permanent:
                return None
            if attempt < MAX_RETRIES - 1:
                time.sleep(2**attempt)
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
    output_dir: Path,
    stats: RunStats,
    options: VisionFirstOptions,
    elapsed: float,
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
        "cleanup": {
            "ran": stats.cleanup_ran,
            "model": (options.cleanup_model or options.model)
            if stats.cleanup_ran
            else None,
            "input_tokens": stats.cleanup_input_tokens,
            "output_tokens": stats.cleanup_output_tokens,
            "rejected": stats.cleanup_rejected,
            "rejection_reason": stats.cleanup_rejection_reason,
            "cardinality": stats.cleanup_cardinality,
            "fig_leaks_scrubbed": stats.cleanup_fig_leaks,
        },
        "url_guard": {
            "hallucinated_urls_neutralized": stats.hallucinated_urls,
            "dropped_urls": stats.dropped_urls,
        },
        "media": {
            "figures_detected": stats.figures_detected,
            "figures_cropped": stats.figures_cropped,
            "crop_failures": stats.crop_failures,
            "errors": stats.crop_errors,
        },
    }
    (output_dir / "metadata.json").write_text(json.dumps(meta, indent=2))
