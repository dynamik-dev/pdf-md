from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from unittest.mock import MagicMock

import pymupdf
import pytest

from pdf2md import figure_crop, vision_first
from pdf2md.vision_first import VisionFirstOptions


@pytest.fixture
def small_pdf(tmp_path: Path) -> Path:
    """Build a small 3-page PDF with distinct text per page."""
    doc = pymupdf.open()
    for i, text in enumerate(["page one", "page two", "page three"]):
        page = doc.new_page()
        page.insert_text((72, 72), text)
    path = tmp_path / "small.pdf"
    doc.save(path)
    doc.close()
    return path


@pytest.fixture
def pdf_with_url(tmp_path: Path) -> Path:
    """Build a 1-page PDF with a visible URL in the text layer."""
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "See https://real.example/docs for details.")
    path = tmp_path / "with_url.pdf"
    doc.save(path)
    doc.close()
    return path


def test_convert_writes_per_page_markdown_and_merges(small_pdf, tmp_path):
    out = tmp_path / "out"

    in_flight = 0
    peak = 0
    lock = threading.Lock()

    def fake_describe_page(image_path, prompt, model, max_tokens):
        nonlocal in_flight, peak
        with lock:
            in_flight += 1
            peak = max(peak, in_flight)
        time.sleep(0.02)
        with lock:
            in_flight -= 1
        page_num = image_path.parent.name
        return f"# Page {page_num}\n\nContent", 50, 20

    provider = MagicMock()
    provider.describe_page.side_effect = fake_describe_page

    opts = VisionFirstOptions(
        model="test-model", vision_concurrency=3, rasterize_workers=2
    )
    stats = vision_first.convert(small_pdf, out, provider, opts)

    assert stats.pages_total == 3
    assert stats.pages_done == 3
    assert stats.llm_calls == 3
    assert stats.input_tokens == 150
    assert stats.output_tokens == 60
    assert stats.errors == []

    for i in range(3):
        page_dir = out / "pages" / f"{i:04d}"
        assert (page_dir / "page.png").exists()
        assert (page_dir / "markdown.md").read_text().startswith(f"# Page {i:04d}")
        usage = json.loads((page_dir / "usage.json").read_text())
        assert usage == {"input_tokens": 50, "output_tokens": 20}

    merged = (out / "document.md").read_text()
    assert "# Page 0000" in merged
    assert "# Page 0002" in merged
    assert merged.index("0000") < merged.index("0001") < merged.index("0002")

    meta = json.loads((out / "metadata.json").read_text())
    assert meta["backend"] == "vision-first"
    assert meta["pages_done"] == 3
    assert meta["total_tokens"] == {"input": 150, "output": 60}

    assert peak > 1


def test_convert_is_resumable_skips_cached_pages(small_pdf, tmp_path):
    out = tmp_path / "out"
    provider = MagicMock()
    provider.describe_page.return_value = ("cached?", 10, 5)

    opts = VisionFirstOptions(model="test-model", vision_concurrency=2)
    vision_first.convert(small_pdf, out, provider, opts)

    first_calls = provider.describe_page.call_count
    assert first_calls == 3

    stats2 = vision_first.convert(small_pdf, out, provider, opts)

    assert provider.describe_page.call_count == first_calls
    assert stats2.pages_skipped == 3
    assert stats2.llm_calls == 0


def test_convert_records_errors_on_repeated_failure(small_pdf, tmp_path):
    out = tmp_path / "out"
    provider = MagicMock()
    provider.describe_page.side_effect = RuntimeError("boom")

    opts = VisionFirstOptions(model="test-model", vision_concurrency=2)
    stats = vision_first.convert(small_pdf, out, provider, opts)

    assert stats.llm_calls == 0
    assert len(stats.errors) == 3
    assert all(e["error"] == "failed after retries" for e in stats.errors)
    assert provider.describe_page.call_count == 3 * vision_first.MAX_RETRIES


def test_convert_does_not_retry_on_permanent_status(small_pdf, tmp_path):
    """4xx that indicates a permanent client problem (e.g. 402 insufficient
    credits) must not be retried — burning 3x for a billing wall is wasteful
    and on a real 5xx-as-4xx misclassification would amplify cost."""

    class FakePermanentError(Exception):
        def __init__(self, status_code: int, message: str) -> None:
            super().__init__(message)
            self.status_code = status_code

    out = tmp_path / "out"
    provider = MagicMock()
    provider.describe_page.side_effect = FakePermanentError(402, "no credits")

    opts = VisionFirstOptions(model="test-model", vision_concurrency=2)
    stats = vision_first.convert(small_pdf, out, provider, opts)

    assert stats.llm_calls == 0
    assert len(stats.errors) == 3
    # Exactly one attempt per page — no retries on permanent error.
    assert provider.describe_page.call_count == 3


def test_url_guard_neutralizes_hallucinated_image_url(small_pdf, tmp_path):
    out = tmp_path / "out"

    def fake_describe_page(image_path, prompt, model, max_tokens):
        page_num = image_path.parent.name
        # model invents a URL instead of using `(figure)`
        return (
            f"# Page {page_num}\n\n"
            "![fake header](https://i-made-this-up.example/x.png)\n",
            50,
            20,
        )

    provider = MagicMock()
    provider.describe_page.side_effect = fake_describe_page

    opts = VisionFirstOptions(model="test-model", vision_concurrency=2)
    stats = vision_first.convert(small_pdf, out, provider, opts)

    assert stats.hallucinated_urls == 3
    assert stats.dropped_urls == 0

    for i in range(3):
        page_dir = out / "pages" / f"{i:04d}"
        md = (page_dir / "markdown.md").read_text()
        assert "i-made-this-up.example" not in md
        assert "![fake header](figure)" in md
        report = json.loads((page_dir / "urls_report.json").read_text())
        assert report["hallucinated_count"] == 1
        assert report["expected"] == []

    meta = json.loads((out / "metadata.json").read_text())
    assert meta["url_guard"]["hallucinated_urls_neutralized"] == 3


def test_url_guard_preserves_real_pdf_urls(pdf_with_url, tmp_path):
    out = tmp_path / "out"

    def fake_describe_page(image_path, prompt, model, max_tokens):
        return (
            "Reference: [docs](https://real.example/docs)\n"
            "Also: [fake](https://not-in-pdf.example/evil)\n",
            50,
            20,
        )

    provider = MagicMock()
    provider.describe_page.side_effect = fake_describe_page

    opts = VisionFirstOptions(model="test-model", vision_concurrency=1)
    stats = vision_first.convert(pdf_with_url, out, provider, opts)

    md = (out / "pages" / "0000" / "markdown.md").read_text()
    # Real PDF URL preserved
    assert "[docs](https://real.example/docs)" in md
    # Hallucinated text link stripped to plain text
    assert "not-in-pdf.example" not in md
    assert "fake" in md
    assert stats.hallucinated_urls == 1


def test_convert_rpm_throttle_spaces_requests(small_pdf, tmp_path):
    out = tmp_path / "out"
    timestamps = []
    lock = threading.Lock()

    def fake_describe_page(image_path, prompt, model, max_tokens):
        with lock:
            timestamps.append(time.monotonic())
        return "ok", 1, 1

    provider = MagicMock()
    provider.describe_page.side_effect = fake_describe_page

    # 600 rpm => 0.1s min interval; 3 pages => span >= 0.2s
    opts = VisionFirstOptions(
        model="test-model",
        vision_concurrency=3,
        requests_per_minute=600,
    )
    vision_first.convert(small_pdf, out, provider, opts)

    assert len(timestamps) == 3
    span = timestamps[-1] - timestamps[0]
    assert span >= 0.18, f"expected >=0.18s span, got {span:.3f}s"


@pytest.fixture
def one_page_pdf(tmp_path: Path) -> Path:
    """Single-page PDF with body text — used for figure-crop tests."""
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "figure crop test page")
    path = tmp_path / "one.pdf"
    doc.save(path)
    doc.close()
    return path


def test_fig_token_rewritten_to_local_crop(one_page_pdf, tmp_path):
    out = tmp_path / "out"

    def fake_describe_page(image_path, prompt, model, max_tokens):
        return (
            "# Page\n\n"
            "![hero photo](FIG:100,100,500,500)\n"
            "\n"
            "Some text after.\n"
            "\n"
            "![chart](FIG:600,200,900,800)\n",
            50,
            20,
        )

    provider = MagicMock()
    provider.describe_page.side_effect = fake_describe_page

    opts = VisionFirstOptions(model="test-model", vision_concurrency=1)
    stats = vision_first.convert(one_page_pdf, out, provider, opts)

    md = (out / "pages" / "0000" / "markdown.md").read_text()
    assert "FIG:" not in md
    assert "(figure)" not in md
    assert "images/p0000-fig01.png" in md
    assert "images/p0000-fig02.png" in md

    assert (out / "images" / "p0000-fig01.png").exists()
    assert (out / "images" / "p0000-fig02.png").exists()

    assert stats.figures_detected == 2
    assert stats.figures_cropped == 2
    assert stats.crop_failures == 0

    meta = json.loads((out / "metadata.json").read_text())
    assert meta["media"]["figures_detected"] == 2
    assert meta["media"]["figures_cropped"] == 2
    assert meta["media"]["crop_failures"] == 0


def test_fig_crop_falls_back_when_degenerate(one_page_pdf, tmp_path):
    out = tmp_path / "out"

    def fake_describe_page(image_path, prompt, model, max_tokens):
        return (
            "# Page\n\n![tiny](FIG:0,0,1,1)\n",
            50,
            20,
        )

    provider = MagicMock()
    provider.describe_page.side_effect = fake_describe_page

    opts = VisionFirstOptions(model="test-model", vision_concurrency=1)
    stats = vision_first.convert(one_page_pdf, out, provider, opts)

    md = (out / "pages" / "0000" / "markdown.md").read_text()
    assert "FIG:" not in md
    assert "![tiny](figure)" in md

    assert stats.figures_detected == 1
    assert stats.figures_cropped == 0
    assert stats.crop_failures == 1
    assert stats.crop_errors and "degenerate" in stats.crop_errors[0]

    meta = json.loads((out / "metadata.json").read_text())
    assert meta["media"]["crop_failures"] == 1
    assert meta["media"]["errors"]


def test_mixed_fig_and_literal_figure(one_page_pdf, tmp_path):
    out = tmp_path / "out"

    def fake_describe_page(image_path, prompt, model, max_tokens):
        return (
            "# Page\n\n![real photo](FIG:100,100,600,600)\n\n![decorative](figure)\n",
            50,
            20,
        )

    provider = MagicMock()
    provider.describe_page.side_effect = fake_describe_page

    opts = VisionFirstOptions(model="test-model", vision_concurrency=1)
    stats = vision_first.convert(one_page_pdf, out, provider, opts)

    md = (out / "pages" / "0000" / "markdown.md").read_text()
    assert "images/p0000-fig01.png" in md
    assert "![decorative](figure)" in md

    assert (out / "images" / "p0000-fig01.png").exists()

    assert stats.figures_detected == 1
    assert stats.figures_cropped == 1
    assert stats.crop_failures == 0


def _cleanup_describe_page(image_path, prompt, model, max_tokens):
    page_num = image_path.parent.name
    return (
        f"# Page {page_num}\n\n"
        "Price: $50/month. Promo code: SAVE20.\n\n"
        "![chart](figure)\n",
        50,
        20,
    )


def test_cleanup_accepted_when_cardinality_preserved(small_pdf, tmp_path):
    out = tmp_path / "out"

    def fake_clean(markdown, model, max_tokens):
        # Reformat lightly but keep all facts (price, code, image ref).
        return (
            markdown.replace(
                "Price: $50/month. Promo code: SAVE20.",
                "- Price: $50/month\n- Promo code: SAVE20",
            ),
            100,
            80,
        )

    provider = MagicMock()
    provider.describe_page.side_effect = _cleanup_describe_page
    provider.clean_document.side_effect = fake_clean

    opts = VisionFirstOptions(
        model="test-model",
        vision_concurrency=2,
        cleanup=True,
    )
    stats = vision_first.convert(small_pdf, out, provider, opts)

    assert stats.cleanup_ran is True
    assert stats.cleanup_rejected is False
    final = (out / "document.md").read_text()
    assert "- Price: $50/month" in final
    assert "- Promo code: SAVE20" in final

    meta = json.loads((out / "metadata.json").read_text())
    assert meta["cleanup"]["ran"] is True
    assert meta["cleanup"]["rejected"] is False
    assert meta["cleanup"]["rejection_reason"] is None
    assert meta["cleanup"]["cardinality"]["high_value_drops"] == 0


def test_cleanup_rejected_when_high_value_dropped(small_pdf, tmp_path):
    out = tmp_path / "out"

    def fake_clean(markdown, model, max_tokens):
        # Strip the $50 price entirely — high-value cardinality drop.
        stripped = markdown.replace("Price: $50/month. ", "")
        return stripped, 100, 80

    provider = MagicMock()
    provider.describe_page.side_effect = _cleanup_describe_page
    provider.clean_document.side_effect = fake_clean

    opts = VisionFirstOptions(
        model="test-model",
        vision_concurrency=2,
        cleanup=True,
    )
    stats = vision_first.convert(small_pdf, out, provider, opts)

    assert stats.cleanup_ran is True
    assert stats.cleanup_rejected is True
    assert stats.cleanup_rejection_reason
    assert "currency" in stats.cleanup_rejection_reason

    raw = (out / "document.raw.md").read_text()
    final = (out / "document.md").read_text()
    assert final == raw
    assert "$50/month" in final

    meta = json.loads((out / "metadata.json").read_text())
    assert meta["cleanup"]["rejected"] is True
    assert meta["cleanup"]["cardinality"]["high_value_drops"] >= 1
    assert meta["cleanup"]["cardinality"]["categories"]["currency"]["dropped"] >= 1


def test_cleanup_rejected_when_malformed_table_introduced(small_pdf, tmp_path):
    out = tmp_path / "out"

    def fake_clean(markdown, model, max_tokens):
        # Header row with no separator row underneath — malformed_table defect.
        return (
            markdown + "\n\n| Plan | Price |\nBasic | $10 |\nPro | $20 |\n",
            100,
            80,
        )

    provider = MagicMock()
    provider.describe_page.side_effect = _cleanup_describe_page
    provider.clean_document.side_effect = fake_clean

    opts = VisionFirstOptions(
        model="test-model",
        vision_concurrency=2,
        cleanup=True,
    )
    stats = vision_first.convert(small_pdf, out, provider, opts)

    assert stats.cleanup_ran is True
    assert stats.cleanup_rejected is True
    assert "malformed_table" in (stats.cleanup_rejection_reason or "")

    raw = (out / "document.raw.md").read_text()
    final = (out / "document.md").read_text()
    assert final == raw

    meta = json.loads((out / "metadata.json").read_text())
    assert meta["cleanup"]["rejected"] is True


def test_cleanup_fig_leak_scrubbed(small_pdf, tmp_path):
    out = tmp_path / "out"

    def fake_clean(markdown, model, max_tokens):
        # Model invents a FIG token that never went through figure_crop.
        return (
            markdown + "\n\n![chart](FIG:100,100,500,500)\n",
            100,
            80,
        )

    provider = MagicMock()
    provider.describe_page.side_effect = _cleanup_describe_page
    provider.clean_document.side_effect = fake_clean

    opts = VisionFirstOptions(
        model="test-model",
        vision_concurrency=2,
        cleanup=True,
    )
    stats = vision_first.convert(small_pdf, out, provider, opts)

    assert stats.cleanup_fig_leaks >= 1
    final = (out / "document.md").read_text()
    assert "FIG:" not in final
    assert "![chart](figure)" in final

    meta = json.loads((out / "metadata.json").read_text())
    assert meta["cleanup"]["fig_leaks_scrubbed"] >= 1


def test_cleanup_writes_full_cardinality_report(small_pdf, tmp_path):
    """When cleanup runs, the full per-category before/after/dropped/added diff
    is written next to cleanup_urls_report.json regardless of accept/reject."""
    out = tmp_path / "out"

    def fake_clean(markdown, model, max_tokens):
        # Strip the $50 price entirely — high-value cardinality drop, rejected.
        return markdown.replace("Price: $50/month. ", ""), 100, 80

    provider = MagicMock()
    provider.describe_page.side_effect = _cleanup_describe_page
    provider.clean_document.side_effect = fake_clean

    opts = VisionFirstOptions(
        model="test-model",
        vision_concurrency=2,
        cleanup=True,
    )
    stats = vision_first.convert(small_pdf, out, provider, opts)

    assert stats.cleanup_rejected is True

    report_path = out / "cleanup_cardinality_report.json"
    assert report_path.exists(), "cardinality report must be written even on reject"
    payload = json.loads(report_path.read_text())

    # Full per-category structure preserved (not the compact summary).
    for cat in (
        "urls",
        "currency",
        "percentages",
        "dates",
        "phones",
        "emails",
        "codes",
        "numbers_with_units",
        "image_refs",
    ):
        assert cat in payload
        for key in ("before", "after", "dropped", "added"):
            assert key in payload[cat]
            assert isinstance(payload[cat][key], list)

    # The dropped $50 should appear in the currency.dropped list — proving
    # the full lists are preserved, not just counts.
    assert "$50" in payload["currency"]["dropped"]
    assert "$50" in payload["currency"]["before"]
    # Table-shape lists round-trip too.
    assert "table_row_counts_before" in payload
    assert "table_column_counts_after" in payload


def test_crop_figures_disabled_scrubs_fig_tokens(one_page_pdf, tmp_path):
    """When crop_figures=False (e.g. --raw), raw FIG: bbox tokens emitted by
    the vision model must still be neutralized to `(figure)` so the output
    renders. Otherwise the markdown contains literal `FIG:y1,x1,y2,x2`
    artifacts."""
    out = tmp_path / "out"

    def fake_describe_page(image_path, prompt, model, max_tokens):
        return (
            "# Page\n\n"
            "![hero photo](FIG:100,100,500,500)\n"
            "\n"
            "Some text after.\n"
            "\n"
            "![chart](FIG:600,200,900,800)\n",
            50,
            20,
        )

    provider = MagicMock()
    provider.describe_page.side_effect = fake_describe_page

    opts = VisionFirstOptions(
        model="test-model",
        vision_concurrency=1,
        crop_figures=False,
        url_guard_enabled=False,
        cleanup=False,
    )
    vision_first.convert(one_page_pdf, out, provider, opts)

    md = (out / "pages" / "0000" / "markdown.md").read_text()
    assert "FIG:" not in md
    assert "![hero photo](figure)" in md
    assert "![chart](figure)" in md


def test_scrub_fig_tokens_single():
    text = "before ![alt](FIG:10,20,30,40) after"
    out, count = figure_crop.scrub_fig_tokens(text)
    assert out == "before ![alt](figure) after"
    assert count == 1


def test_scrub_fig_tokens_multiple():
    text = (
        "![a](FIG:0,0,100,100)\n"
        "middle\n"
        "![b](FIG:200,200,400,400)\n"
        "tail ![c](FIG:1,2,3,4)"
    )
    out, count = figure_crop.scrub_fig_tokens(text)
    assert count == 3
    assert "FIG:" not in out
    assert out.count("(figure)") == 3
    assert "![a](figure)" in out
    assert "![b](figure)" in out
    assert "![c](figure)" in out


def test_scrub_fig_tokens_mixed_with_literal_figure():
    text = (
        "![already crop-failed](figure)\n"
        "![real bbox](FIG:50,60,500,600)\n"
        "![also already](figure)\n"
    )
    out, count = figure_crop.scrub_fig_tokens(text)
    # Only the FIG token gets rewritten; existing (figure) literals untouched.
    assert count == 1
    assert out.count("(figure)") == 3
    assert "FIG:" not in out
    assert "![real bbox](figure)" in out
    # The pre-existing literals are preserved verbatim.
    assert "![already crop-failed](figure)" in out
    assert "![also already](figure)" in out


def test_scrub_fig_tokens_preserves_alt_text():
    text = "![Q1 2024 revenue chart, in USD millions](FIG:120,40,880,560)"
    out, count = figure_crop.scrub_fig_tokens(text)
    assert count == 1
    assert out == "![Q1 2024 revenue chart, in USD millions](figure)"


def test_scrub_fig_tokens_no_match_returns_zero():
    text = "no figs here, just prose and ![img](images/p0001-fig01.png)"
    out, count = figure_crop.scrub_fig_tokens(text)
    assert count == 0
    assert out == text


def test_split_top_level_sections_no_headings():
    assert vision_first._split_top_level_sections("just some prose") == [
        "just some prose"
    ]
    assert vision_first._split_top_level_sections("") == []
    assert vision_first._split_top_level_sections("   \n\n  ") == []


def test_split_top_level_sections_single_heading():
    md = "# Only Heading\n\nbody text.\n"
    assert vision_first._split_top_level_sections(md) == [md]


def test_split_top_level_sections_multiple_headings():
    md = (
        "preamble line\n\n"
        "# Section A\n\nbody A\n\n"
        "# Section B\n\nbody B\n\n"
        "# Section C\n\nbody C\n"
    )
    sections = vision_first._split_top_level_sections(md)
    assert len(sections) == 4
    assert sections[0].startswith("preamble")
    assert sections[1].startswith("# Section A")
    assert sections[2].startswith("# Section B")
    assert sections[3].startswith("# Section C")
    assert "body A" in sections[1]
    assert "body B" in sections[2]
    assert "body C" in sections[3]


def test_split_top_level_sections_ignores_subheadings():
    md = "# Top\n\n## Sub\n\nbody\n\n### Subsub\n\nmore\n"
    assert vision_first._split_top_level_sections(md) == [md]


def test_cleanup_fans_out_per_top_level_section(small_pdf, tmp_path):
    out = tmp_path / "out"

    calls = []
    lock = threading.Lock()

    def fake_clean(markdown, model, max_tokens):
        with lock:
            calls.append(markdown)
        return markdown.upper(), 10, 5

    provider = MagicMock()
    provider.describe_page.side_effect = _cleanup_describe_page
    provider.clean_document.side_effect = fake_clean

    opts = VisionFirstOptions(model="test-model", vision_concurrency=2, cleanup=True)
    stats = vision_first.convert(small_pdf, out, provider, opts)

    assert stats.cleanup_ran is True
    assert len(calls) == 3
    assert all(c.startswith("# Page 000") for c in calls)
    assert stats.cleanup_input_tokens == 30
    assert stats.cleanup_output_tokens == 15


def test_cleanup_falls_back_to_single_chunk_when_no_top_level_headings(
    small_pdf, tmp_path
):
    out = tmp_path / "out"

    def describe(image_path, prompt, model, max_tokens):
        return ("plain prose with $50 fact, no headings.\n", 50, 20)

    call_count = {"n": 0}

    def fake_clean(markdown, model, max_tokens):
        call_count["n"] += 1
        return markdown, 10, 5

    provider = MagicMock()
    provider.describe_page.side_effect = describe
    provider.clean_document.side_effect = fake_clean

    opts = VisionFirstOptions(model="test-model", vision_concurrency=2, cleanup=True)
    vision_first.convert(small_pdf, out, provider, opts)

    assert call_count["n"] == 1


def test_cleanup_rpm_throttle_spaces_section_calls(small_pdf, tmp_path):
    """Cleanup fan-out must respect cleanup_rpm so a 5000-section run can't
    burst its provider faster than the configured cap."""
    out = tmp_path / "out"
    timestamps = []
    lock = threading.Lock()

    def fake_clean(markdown, model, max_tokens):
        with lock:
            timestamps.append(time.monotonic())
        return markdown, 10, 5

    provider = MagicMock()
    provider.describe_page.side_effect = _cleanup_describe_page
    provider.clean_document.side_effect = fake_clean

    # 3 sections (one per page) at 600 rpm => 0.1s min interval, span >= 0.18s.
    opts = VisionFirstOptions(
        model="test-model",
        vision_concurrency=2,
        cleanup=True,
        cleanup_concurrency=8,
        cleanup_rpm=600,
    )
    vision_first.convert(small_pdf, out, provider, opts)

    assert len(timestamps) == 3
    span = timestamps[-1] - timestamps[0]
    assert span >= 0.18, f"expected >=0.18s span, got {span:.3f}s"


def test_cleanup_concurrency_caps_in_flight_section_calls(small_pdf, tmp_path):
    out = tmp_path / "out"
    in_flight = 0
    peak = 0
    lock = threading.Lock()

    def fake_clean(markdown, model, max_tokens):
        nonlocal in_flight, peak
        with lock:
            in_flight += 1
            peak = max(peak, in_flight)
        time.sleep(0.05)
        with lock:
            in_flight -= 1
        return markdown, 10, 5

    provider = MagicMock()
    provider.describe_page.side_effect = _cleanup_describe_page
    provider.clean_document.side_effect = fake_clean

    opts = VisionFirstOptions(
        model="test-model",
        vision_concurrency=2,
        cleanup=True,
        cleanup_concurrency=1,
    )
    vision_first.convert(small_pdf, out, provider, opts)

    assert peak == 1, f"expected peak 1 at concurrency=1, got {peak}"


def test_cleanup_section_failure_rejects_entire_cleanup(small_pdf, tmp_path):
    out = tmp_path / "out"

    call_count = {"n": 0}

    def fake_clean(markdown, model, max_tokens):
        call_count["n"] += 1
        if call_count["n"] == 2:
            raise RuntimeError("section 2 failed")
        return markdown, 10, 5

    provider = MagicMock()
    provider.describe_page.side_effect = _cleanup_describe_page
    provider.clean_document.side_effect = fake_clean

    opts = VisionFirstOptions(model="test-model", vision_concurrency=2, cleanup=True)
    stats = vision_first.convert(small_pdf, out, provider, opts)

    raw = (out / "document.raw.md").read_text()
    final = (out / "document.md").read_text()
    assert final == raw
    assert any(
        e.get("stage") == "cleanup" and "section 2 failed" in e.get("error", "")
        for e in stats.errors
    )
