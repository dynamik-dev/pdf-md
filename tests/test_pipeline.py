import json
from pathlib import Path
from unittest.mock import patch, MagicMock

from pdf2md.pipeline import convert, ConvertOptions
from pdf2md.models import Document, ImageInfo


def _mock_marker_run(pdf_path, output_dir):
    """Simulate marker pass output."""
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "images").mkdir(exist_ok=True)
    (output_dir / "raw").mkdir(exist_ok=True)
    (output_dir / "raw" / "document.md").write_text("# Title\n\n![](images/fig.png)\n")
    from PIL import Image
    img = Image.new("RGB", (100, 100))
    img.save(output_dir / "images" / "fig.png")

    return Document(
        input_pdf=pdf_path,
        output_dir=output_dir,
        raw_markdown="# Title\n\n![](images/fig.png)\n",
        images=[
            ImageInfo(
                path=output_dir / "images" / "fig.png",
                reference="![](images/fig.png)",
            ),
        ],
        metadata={"table_of_contents": [], "page_stats": []},
    )


def test_convert_full_pipeline(tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    pdf_path = tmp_path / "test.pdf"
    pdf_path.write_bytes(b"fake pdf")
    output_dir = tmp_path / "output"

    with patch("pdf2md.pipeline.marker_pass") as mock_mp, \
         patch("pdf2md.pipeline.classifier") as mock_cls, \
         patch("pdf2md.pipeline.vision_pass") as mock_vp:

        mock_mp.run.side_effect = _mock_marker_run

        def classify_side_effect(images):
            for img in images:
                img.category = "data-bearing"
            return images
        mock_cls.classify.side_effect = classify_side_effect

        def augment_side_effect(doc, provider, opts):
            for img in doc.images:
                if img.category == "data-bearing":
                    img.extracted_content = "| Data |"
                    img.tokens_used = 50
            doc.metadata["llm_calls"] = 1
            doc.metadata["total_tokens"] = {"input": 500, "output": 50}
            return doc
        mock_vp.augment.side_effect = augment_side_effect
        mock_vp.AugmentOptions = MagicMock()

        opts = ConvertOptions(llm_provider="anthropic", llm_model="claude-sonnet-4-20250514")
        result = convert(pdf_path, output_dir, opts)

    assert (output_dir / "document.md").exists()
    assert (output_dir / "metadata.json").exists()
    final_md = (output_dir / "document.md").read_text()
    assert "| Data |" in final_md

    meta = json.loads((output_dir / "metadata.json").read_text())
    assert meta["input"] == "test.pdf"


def test_convert_no_llm_mode(tmp_path):
    pdf_path = tmp_path / "test.pdf"
    pdf_path.write_bytes(b"fake pdf")
    output_dir = tmp_path / "output"

    with patch("pdf2md.pipeline.marker_pass") as mock_mp, \
         patch("pdf2md.pipeline.classifier") as mock_cls, \
         patch("pdf2md.pipeline.vision_pass") as mock_vp:

        mock_mp.run.side_effect = _mock_marker_run

        opts = ConvertOptions(no_llm=True)
        result = convert(pdf_path, output_dir, opts)

    mock_cls.classify.assert_not_called()
    mock_vp.augment.assert_not_called()
    assert (output_dir / "document.md").exists()
    final_md = (output_dir / "document.md").read_text()
    raw_md = (output_dir / "raw" / "document.md").read_text()
    assert final_md == raw_md


def test_convert_image_mode_none(tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    pdf_path = tmp_path / "test.pdf"
    pdf_path.write_bytes(b"fake pdf")
    output_dir = tmp_path / "output"

    with patch("pdf2md.pipeline.marker_pass") as mock_mp, \
         patch("pdf2md.pipeline.classifier") as mock_cls, \
         patch("pdf2md.pipeline.vision_pass") as mock_vp:

        mock_mp.run.side_effect = _mock_marker_run

        def augment_noop(doc, provider, opts):
            return doc
        mock_vp.augment.side_effect = augment_noop
        mock_vp.AugmentOptions = MagicMock()

        opts = ConvertOptions(image_mode="none")
        result = convert(pdf_path, output_dir, opts)

    mock_cls.classify.assert_not_called()
