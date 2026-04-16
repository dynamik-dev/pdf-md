from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class ImageInfo:
    path: Path
    reference: str  # e.g. "![](images/fig3.png)"
    category: str = "unclassified"  # "decorative" | "photo" | "data-bearing"
    extracted_content: str | None = None
    tokens_used: int = 0


@dataclass
class Document:
    input_pdf: Path
    output_dir: Path
    raw_markdown: str = ""
    images: list[ImageInfo] = field(default_factory=list)
    augmented_markdown: str = ""
    metadata: dict = field(default_factory=dict)
