from __future__ import annotations

import re
from pathlib import Path

import pymupdf

# Permissive URL matcher for plain-text URLs on a page. Trailing punctuation
# (periods, commas, closing brackets/parens) is stripped because these
# frequently get swept into a URL by line-wrap or surrounding prose.
_URL_RE = re.compile(r"https?://[^\s<>\"')\]]+")
_STRIP_TRAILING = ".,;:!?"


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


def extract_page_urls(pdf_path: Path, page_index: int) -> list[str]:
    """Return the set of URLs present on a page — both hyperlink annotations
    and URLs printed in the text layer. Sorted for determinism.

    This is the ground-truth URL set the vision LLM's output will be
    validated against to prevent URL hallucination."""
    urls: set[str] = set()
    with pymupdf.open(pdf_path) as doc:
        page = doc[page_index]
        for link in page.get_links():
            uri = link.get("uri")
            if uri and uri.startswith(("http://", "https://")):
                urls.add(uri)
        for match in _URL_RE.finditer(page.get_text("text")):
            urls.add(match.group(0).rstrip(_STRIP_TRAILING))
    return sorted(urls)
