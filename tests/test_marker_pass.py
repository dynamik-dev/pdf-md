import re
from pathlib import Path
from unittest.mock import patch, MagicMock

from PIL import Image

from pdf2md.marker_pass import run
from pdf2md.models import Document


def test_run_creates_output_structure(tmp_path):
    mock_image = Image.new("RGB", (100, 100), (255, 0, 0))
    mock_rendered = MagicMock()
    mock_rendered.markdown = "# Title\n\n![](image_0.png)\n\nSome text.\n"
    mock_rendered.images = {"image_0.png": mock_image}
    mock_rendered.metadata = {"table_of_contents": [], "page_stats": []}

    output_dir = tmp_path / "output"

    with patch("pdf2md.marker_pass.PdfConverter") as MockConverter, \
         patch("pdf2md.marker_pass.create_model_dict") as mock_models:
        mock_models.return_value = {}
        MockConverter.return_value.return_value = mock_rendered

        doc = run(tmp_path / "test.pdf", output_dir)

    assert (output_dir / "raw" / "document.md").exists()
    assert (output_dir / "images").is_dir()
    assert (output_dir / "images" / "image_0.png").exists()

    raw_md = (output_dir / "raw" / "document.md").read_text()
    assert "![](images/image_0.png)" in raw_md


def test_run_returns_document_with_images(tmp_path):
    mock_image = Image.new("RGB", (100, 100))
    mock_rendered = MagicMock()
    mock_rendered.markdown = "![](img_a.png)\n\n![](img_b.png)\n"
    mock_rendered.images = {
        "img_a.png": mock_image,
        "img_b.png": mock_image,
    }
    mock_rendered.metadata = {"table_of_contents": [], "page_stats": []}

    output_dir = tmp_path / "output"

    with patch("pdf2md.marker_pass.PdfConverter") as MockConverter, \
         patch("pdf2md.marker_pass.create_model_dict") as mock_models:
        mock_models.return_value = {}
        MockConverter.return_value.return_value = mock_rendered

        doc = run(tmp_path / "test.pdf", output_dir)

    assert len(doc.images) == 2
    refs = {img.reference for img in doc.images}
    assert "![](images/img_a.png)" in refs
    assert "![](images/img_b.png)" in refs


def test_run_handles_no_images(tmp_path):
    mock_rendered = MagicMock()
    mock_rendered.markdown = "# Text Only\n\nJust paragraphs.\n"
    mock_rendered.images = {}
    mock_rendered.metadata = {"table_of_contents": [], "page_stats": []}

    output_dir = tmp_path / "output"

    with patch("pdf2md.marker_pass.PdfConverter") as MockConverter, \
         patch("pdf2md.marker_pass.create_model_dict") as mock_models:
        mock_models.return_value = {}
        MockConverter.return_value.return_value = mock_rendered

        doc = run(tmp_path / "test.pdf", output_dir)

    assert doc.images == []
    assert "Just paragraphs" in doc.raw_markdown
