import threading
import time
from pathlib import Path
from unittest.mock import MagicMock

from pdf2md.vision_pass import augment, AugmentOptions
from pdf2md.models import Document, ImageInfo


def _make_provider():
    provider = MagicMock()
    provider.describe_image.return_value = ("| A | B |\n|---|---|\n| 1 | 2 |", 50)
    provider.clean_text.return_value = ("Cleaned text", 20)
    return provider


def test_augment_calls_llm_for_data_bearing(make_image):
    path = make_image(width=100, height=100, name="chart.png")
    doc = Document(
        input_pdf=Path("test.pdf"),
        output_dir=Path("/tmp/out"),
        raw_markdown="![](images/chart.png)\n",
        images=[
            ImageInfo(path=path, reference="![](images/chart.png)", category="data-bearing"),
        ],
    )
    provider = _make_provider()
    opts = AugmentOptions(model="claude-sonnet-4-20250514", max_image_tokens=1024, image_mode="data-only")

    result = augment(doc, provider, opts)

    assert result.images[0].extracted_content == "| A | B |\n|---|---|\n| 1 | 2 |"
    assert result.images[0].tokens_used == 50
    provider.describe_image.assert_called_once()


def test_augment_skips_decorative(make_image):
    path = make_image(width=20, height=20, name="icon.png")
    doc = Document(
        input_pdf=Path("test.pdf"),
        output_dir=Path("/tmp/out"),
        raw_markdown="![](images/icon.png)\n",
        images=[
            ImageInfo(path=path, reference="![](images/icon.png)", category="decorative"),
        ],
    )
    provider = _make_provider()
    opts = AugmentOptions(model="claude-sonnet-4-20250514", max_image_tokens=1024, image_mode="data-only")

    result = augment(doc, provider, opts)

    assert result.images[0].extracted_content is None
    provider.describe_image.assert_not_called()


def test_augment_skips_photos_in_data_only_mode(make_image):
    path = make_image(width=100, height=100, name="photo.png")
    doc = Document(
        input_pdf=Path("test.pdf"),
        output_dir=Path("/tmp/out"),
        raw_markdown="![](images/photo.png)\n",
        images=[
            ImageInfo(path=path, reference="![](images/photo.png)", category="photo"),
        ],
    )
    provider = _make_provider()
    opts = AugmentOptions(model="claude-sonnet-4-20250514", max_image_tokens=1024, image_mode="data-only")

    result = augment(doc, provider, opts)

    assert result.images[0].extracted_content is None
    provider.describe_image.assert_not_called()


def test_augment_processes_photos_in_all_mode(make_image):
    path = make_image(width=100, height=100, name="photo.png")
    doc = Document(
        input_pdf=Path("test.pdf"),
        output_dir=Path("/tmp/out"),
        raw_markdown="![](images/photo.png)\n",
        images=[
            ImageInfo(path=path, reference="![](images/photo.png)", category="photo"),
        ],
    )
    provider = _make_provider()
    opts = AugmentOptions(model="claude-sonnet-4-20250514", max_image_tokens=1024, image_mode="all")

    result = augment(doc, provider, opts)

    assert result.images[0].extracted_content is not None
    provider.describe_image.assert_called_once()
    call_args = provider.describe_image.call_args
    assert "alt-text" in call_args.kwargs["prompt"].lower() or "alt-text" in call_args[0][1].lower()


def test_augment_dry_run_collects_without_calling(make_image, capsys):
    path = make_image(width=100, height=100, name="chart.png")
    doc = Document(
        input_pdf=Path("test.pdf"),
        output_dir=Path("/tmp/out"),
        raw_markdown="![](images/chart.png)\n",
        images=[
            ImageInfo(path=path, reference="![](images/chart.png)", category="data-bearing"),
        ],
    )
    provider = _make_provider()
    opts = AugmentOptions(
        model="claude-sonnet-4-20250514", max_image_tokens=1024,
        image_mode="data-only", dry_run=True,
    )

    result = augment(doc, provider, opts)

    provider.describe_image.assert_not_called()
    assert result.images[0].extracted_content is None
    captured = capsys.readouterr()
    assert "chart.png" in captured.out


def test_augment_handles_provider_error(make_image, monkeypatch):
    path = make_image(width=100, height=100, name="chart.png")
    doc = Document(
        input_pdf=Path("test.pdf"),
        output_dir=Path("/tmp/out"),
        raw_markdown="![](images/chart.png)\n",
        images=[
            ImageInfo(path=path, reference="![](images/chart.png)", category="data-bearing"),
        ],
    )
    provider = _make_provider()
    provider.describe_image.side_effect = Exception("API error")
    opts = AugmentOptions(model="claude-sonnet-4-20250514", max_image_tokens=1024, image_mode="data-only")

    monkeypatch.setattr("pdf2md.vision_pass.time.sleep", lambda _: None)
    result = augment(doc, provider, opts)

    assert result.images[0].extracted_content is None
    assert len(result.metadata.get("errors", [])) > 0


def test_augment_preserves_order_and_runs_concurrently(make_image):
    paths = [make_image(width=100, height=100, name=f"chart{i}.png") for i in range(6)]
    images = [
        ImageInfo(path=p, reference=f"![](images/{p.name})", category="data-bearing")
        for p in paths
    ]
    doc = Document(
        input_pdf=Path("test.pdf"),
        output_dir=Path("/tmp/out"),
        raw_markdown="",
        images=images,
    )

    in_flight = 0
    peak = 0
    lock = threading.Lock()

    def fake_describe(image_path, prompt, model, max_tokens):
        nonlocal in_flight, peak
        with lock:
            in_flight += 1
            peak = max(peak, in_flight)
        time.sleep(0.05)
        with lock:
            in_flight -= 1
        return f"content-for-{image_path.name}", 10

    provider = MagicMock()
    provider.describe_image.side_effect = fake_describe

    opts = AugmentOptions(
        model="claude-sonnet-4-20250514",
        max_image_tokens=1024,
        image_mode="data-only",
        max_concurrency=4,
    )

    result = augment(doc, provider, opts)

    # order preserved
    for i, img in enumerate(result.images):
        assert img.extracted_content == f"content-for-chart{i}.png"
    # concurrency actually happened
    assert peak > 1
    assert peak <= 4
    assert result.metadata["llm_calls"] == 6
    assert result.metadata["total_tokens"]["output"] == 60


def test_augment_rpm_throttle_spaces_requests(make_image):
    paths = [make_image(width=100, height=100, name=f"chart{i}.png") for i in range(5)]
    images = [
        ImageInfo(path=p, reference=f"![](images/{p.name})", category="data-bearing")
        for p in paths
    ]
    doc = Document(
        input_pdf=Path("test.pdf"),
        output_dir=Path("/tmp/out"),
        raw_markdown="",
        images=images,
    )

    timestamps: list[float] = []
    lock = threading.Lock()

    def fake_describe(image_path, prompt, model, max_tokens):
        with lock:
            timestamps.append(time.monotonic())
        return "ok", 1

    provider = MagicMock()
    provider.describe_image.side_effect = fake_describe

    # 600 rpm => 0.1s min interval. With 5 requests and fast provider calls,
    # total span must be >= 4 * 0.1s = 0.4s.
    opts = AugmentOptions(
        model="claude-sonnet-4-20250514",
        max_image_tokens=1024,
        image_mode="data-only",
        max_concurrency=5,
        requests_per_minute=600,
    )

    augment(doc, provider, opts)

    assert len(timestamps) == 5
    span = timestamps[-1] - timestamps[0]
    assert span >= 0.35, f"expected >=0.35s span, got {span:.3f}s"
