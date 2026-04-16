from __future__ import annotations

import re

from pdf2md.models import Document, ImageInfo


def stitch(document: Document) -> Document:
    """Merge extracted image content back into the markdown."""
    if not document.images:
        document.augmented_markdown = document.raw_markdown
        return document

    lookup: dict[str, ImageInfo] = {}
    for img in document.images:
        lookup[img.reference] = img

    markdown = document.raw_markdown

    pattern = re.compile(r"!\[([^\]]*)\]\(([^)]+)\)")
    matches = list(pattern.finditer(markdown))

    for match in reversed(matches):
        full_ref = match.group(0)
        img_path = match.group(2)

        img_info = lookup.get(full_ref)
        if img_info is None or img_info.extracted_content is None:
            continue

        if img_info.category == "photo":
            new_ref = f"![{img_info.extracted_content}]({img_path})"
            markdown = markdown[:match.start()] + new_ref + markdown[match.end():]
        else:
            insertion = f"\n\n{img_info.extracted_content}"
            markdown = markdown[:match.end()] + insertion + markdown[match.end():]

    document.augmented_markdown = markdown
    return document
