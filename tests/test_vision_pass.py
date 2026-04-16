from pathlib import Path
from unittest.mock import MagicMock
from dataclasses import dataclass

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
