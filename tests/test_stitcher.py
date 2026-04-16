from pdf2md.stitcher import stitch
from pdf2md.models import Document, ImageInfo
from pathlib import Path


def test_stitch_inserts_content_below_image():
    doc = Document(
        input_pdf=Path("test.pdf"),
        output_dir=Path("/tmp/out"),
        raw_markdown="# Title\n\n![](images/fig1.png)\n\nSome text.\n",
        images=[
            ImageInfo(
                path=Path("/tmp/out/images/fig1.png"),
                reference="![](images/fig1.png)",
                category="data-bearing",
                extracted_content="| A | B |\n|---|---|\n| 1 | 2 |",
            ),
        ],
    )
    result = stitch(doc)
    assert "![](images/fig1.png)" in result.augmented_markdown
    assert "| A | B |" in result.augmented_markdown
    img_pos = result.augmented_markdown.index("![](images/fig1.png)")
    table_pos = result.augmented_markdown.index("| A | B |")
    assert table_pos > img_pos


def test_stitch_updates_alt_text_from_extracted_content():
    doc = Document(
        input_pdf=Path("test.pdf"),
        output_dir=Path("/tmp/out"),
        raw_markdown="# Title\n\n![](images/fig1.png)\n\nText.\n",
        images=[
            ImageInfo(
                path=Path("/tmp/out/images/fig1.png"),
                reference="![](images/fig1.png)",
                category="photo",
                extracted_content="A sunset over the ocean",
            ),
        ],
    )
    result = stitch(doc)
    assert "![A sunset over the ocean](images/fig1.png)" in result.augmented_markdown


def test_stitch_skips_images_without_content():
    doc = Document(
        input_pdf=Path("test.pdf"),
        output_dir=Path("/tmp/out"),
        raw_markdown="![](images/fig1.png)\n",
        images=[
            ImageInfo(
                path=Path("/tmp/out/images/fig1.png"),
                reference="![](images/fig1.png)",
                category="decorative",
                extracted_content=None,
            ),
        ],
    )
    result = stitch(doc)
    assert result.augmented_markdown == "![](images/fig1.png)\n"


def test_stitch_handles_multiple_images():
    doc = Document(
        input_pdf=Path("test.pdf"),
        output_dir=Path("/tmp/out"),
        raw_markdown="![](images/a.png)\n\nMiddle text.\n\n![](images/b.png)\n",
        images=[
            ImageInfo(
                path=Path("/tmp/out/images/a.png"),
                reference="![](images/a.png)",
                category="data-bearing",
                extracted_content="Table A content",
            ),
            ImageInfo(
                path=Path("/tmp/out/images/b.png"),
                reference="![](images/b.png)",
                category="data-bearing",
                extracted_content="Table B content",
            ),
        ],
    )
    result = stitch(doc)
    assert "Table A content" in result.augmented_markdown
    assert "Table B content" in result.augmented_markdown


def test_stitch_no_images():
    doc = Document(
        input_pdf=Path("test.pdf"),
        output_dir=Path("/tmp/out"),
        raw_markdown="# Just text\n\nNo images here.\n",
        images=[],
    )
    result = stitch(doc)
    assert result.augmented_markdown == doc.raw_markdown
