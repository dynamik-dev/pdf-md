from __future__ import annotations

import re
from pathlib import Path

from marker.converters.pdf import PdfConverter
from marker.models import create_model_dict

from pdf2md.models import Document, ImageInfo


def run(pdf_path: Path, output_dir: Path) -> Document:
    """Run Marker on a PDF and return a Document with extracted markdown and images."""
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "images").mkdir(exist_ok=True)
    (output_dir / "raw").mkdir(exist_ok=True)

    models = create_model_dict()
    converter = PdfConverter(artifact_dict=models)
    rendered = converter(str(pdf_path))

    for filename, pil_image in rendered.images.items():
        pil_image.save(output_dir / "images" / filename)

    markdown = rendered.markdown
    for filename in rendered.images:
        markdown = markdown.replace(f"]({filename})", f"](images/{filename})")

    (output_dir / "raw" / "document.md").write_text(markdown)

    images = []
    pattern = re.compile(r"(!\[[^\]]*\]\(images/[^)]+\))")
    for match in pattern.finditer(markdown):
        reference = match.group(1)
        fname_match = re.search(r"\(images/([^)]+)\)", reference)
        if fname_match:
            fname = fname_match.group(1)
            images.append(ImageInfo(
                path=output_dir / "images" / fname,
                reference=reference,
            ))

    return Document(
        input_pdf=pdf_path,
        output_dir=output_dir,
        raw_markdown=markdown,
        images=images,
        metadata=rendered.metadata,
    )
