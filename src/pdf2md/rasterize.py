from __future__ import annotations

from pathlib import Path

import pymupdf


def rasterize_page(pdf_path: Path, page_index: int, out_path: Path, dpi: int = 200) -> None:
    """Render one PDF page to PNG at the given DPI. Writes to out_path."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with pymupdf.open(pdf_path) as doc:
        page = doc[page_index]
        scale = dpi / 72.0
        pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False)
        pix.save(out_path)


def page_count(pdf_path: Path) -> int:
    with pymupdf.open(pdf_path) as doc:
        return doc.page_count


def extract_text_layer(pdf_path: Path, page_index: int) -> str:
    """Return the embedded text layer for a page, or '' if none."""
    with pymupdf.open(pdf_path) as doc:
        return doc[page_index].get_text("text")
