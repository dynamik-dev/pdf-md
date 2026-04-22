from __future__ import annotations

import re
from dataclasses import dataclass

# Markdown link/image patterns.
# Matches  ![alt](url)   and   [text](url)   where url starts with http(s).
_IMAGE_LINK_RE = re.compile(r"(!\[[^\]]*\])\((https?://[^\s)]+)\)")
_TEXT_LINK_RE = re.compile(r"(?<!\!)(\[[^\]]*\])\((https?://[^\s)]+)\)")


@dataclass(frozen=True)
class UrlReport:
    expected: list[str]
    found: list[str]
    missing: list[str]  # expected - found: URLs present in the PDF but dropped by the LLM
    extra: list[str]    # found - expected: URLs the LLM invented


def find_urls(markdown: str) -> list[str]:
    """Return every HTTP/HTTPS URL appearing as a markdown link target."""
    found: set[str] = set()
    for _, url in _IMAGE_LINK_RE.findall(markdown):
        found.add(url)
    for _, url in _TEXT_LINK_RE.findall(markdown):
        found.add(url)
    return sorted(found)


def audit(markdown: str, expected: list[str]) -> UrlReport:
    """Compare URLs in `markdown` against the expected set from the PDF."""
    found = find_urls(markdown)
    expected_set = set(expected)
    found_set = set(found)
    return UrlReport(
        expected=sorted(expected_set),
        found=found,
        missing=sorted(expected_set - found_set),
        extra=sorted(found_set - expected_set),
    )


def neutralize(markdown: str, expected: list[str]) -> tuple[str, UrlReport]:
    """Rewrite hallucinated image URLs to `(figure)` and drop hallucinated
    text-link URLs to plain text. Any URL present in the PDF is left alone.

    Returns the rewritten markdown and an UrlReport describing what was
    found vs. expected. Text-link hallucinations are converted to plain
    bracketed text because we can't pick a safe replacement URL."""
    expected_set = set(expected)

    def _img_sub(m: re.Match) -> str:
        alt, url = m.group(1), m.group(2)
        return m.group(0) if url in expected_set else f"{alt}(figure)"

    def _text_sub(m: re.Match) -> str:
        text, url = m.group(1), m.group(2)
        if url in expected_set:
            return m.group(0)
        return text.lstrip("[").rstrip("]")

    rewritten = _IMAGE_LINK_RE.sub(_img_sub, markdown)
    rewritten = _TEXT_LINK_RE.sub(_text_sub, rewritten)
    return rewritten, audit(rewritten, expected)
