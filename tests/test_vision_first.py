from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from unittest.mock import MagicMock

import pymupdf
import pytest

from pdf2md import vision_first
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

    opts = VisionFirstOptions(model="test-model", vision_concurrency=3, rasterize_workers=2)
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


def test_url_guard_neutralizes_hallucinated_image_url(small_pdf, tmp_path):
    out = tmp_path / "out"

    def fake_describe_page(image_path, prompt, model, max_tokens):
        page_num = image_path.parent.name
        # model invents a URL instead of using `(figure)`
        return (
            f"# Page {page_num}\n\n"
            "![fake header](https://i-made-this-up.example/x.png)\n",
            50, 20,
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
            50, 20,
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
