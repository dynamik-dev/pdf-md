from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image

logger = logging.getLogger(__name__)

# Matches  ![alt](FIG:y1,x1,y2,x2)  where coords are integers in 0..1000
# (Gemini-style normalized bbox: y_min, x_min, y_max, x_max).
_FIG_RE = re.compile(
    r"(!\[[^\]]*\])\(FIG:\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\)"
)

NORM_MAX = 1000


@dataclass(frozen=True)
class CropReport:
    detected: int = 0
    cropped: int = 0
    failures: int = 0
    errors: list[str] = field(default_factory=list)


def scrub_fig_tokens(text: str) -> tuple[str, int]:
    """Rewrite any surviving `FIG:y1,x1,y2,x2` tokens to `![alt](figure)`.

    Returns ``(rewritten_text, count)`` where ``count`` is the number of FIG
    tokens replaced. Used by post-cleanup passes to neutralize bbox tokens that
    leak through when the model re-emits markdown after figure cropping.
    """
    count = 0

    def _sub(m: re.Match[str]) -> str:
        nonlocal count
        count += 1
        return f"{m.group(1)}(figure)"

    new_text = _FIG_RE.sub(_sub, text)
    return new_text, count


def crop_page_figures(
    markdown: str,
    page_png: Path,
    images_dir: Path,
    page_index: int,
    rel_prefix: str = "images",
) -> tuple[str, CropReport]:
    """Replace ![alt](FIG:y1,x1,y2,x2) tokens with cropped image references.

    For each FIG token, crop the region from `page_png`, save to `images_dir`,
    and rewrite the link target to `{rel_prefix}/p{NNNN}-fig{MM}.png`. On any
    parse/crop failure, fall back to `(figure)` so the document remains valid.

    Returns the rewritten markdown plus a CropReport summarizing detections,
    successful crops, and per-failure error messages.
    """
    if "FIG:" not in markdown:
        return markdown, CropReport()

    matches = list(_FIG_RE.finditer(markdown))
    if not matches:
        return markdown, CropReport()

    detected = len(matches)

    try:
        img = Image.open(page_png)
        img.load()
    except Exception as e:  # noqa: BLE001
        logger.warning(
            "could not open page image %s: %s — dropping FIG refs", page_png, e
        )
        rewritten = _FIG_RE.sub(lambda m: f"{m.group(1)}(figure)", markdown)
        err = f"page {page_index}: could not open page image: {e}"
        return rewritten, CropReport(
            detected=detected,
            cropped=0,
            failures=detected,
            errors=[err] * detected,
        )

    width, height = img.size
    images_dir.mkdir(parents=True, exist_ok=True)

    cropped_count = 0
    errors: list[str] = []
    replacements: list[tuple[int, int, str]] = []
    for idx, m in enumerate(matches, start=1):
        alt = m.group(1)
        try:
            y1_n, x1_n, y2_n, x2_n = (int(m.group(i)) for i in range(2, 6))
            left = max(0, int(x1_n / NORM_MAX * width))
            top = max(0, int(y1_n / NORM_MAX * height))
            right = min(width, int(x2_n / NORM_MAX * width))
            bottom = min(height, int(y2_n / NORM_MAX * height))
            if right - left < 4 or bottom - top < 4:
                raise ValueError(f"degenerate crop {(left, top, right, bottom)}")
            out_name = f"p{page_index:04d}-fig{idx:02d}.png"
            img.crop((left, top, right, bottom)).save(images_dir / out_name)
            replacement = f"{alt}({rel_prefix}/{out_name})"
            cropped_count += 1
        except Exception as e:  # noqa: BLE001
            logger.warning(
                "figure crop failed on page %d fig %d: %s", page_index, idx, e
            )
            replacement = f"{alt}(figure)"
            errors.append(f"page {page_index} fig {idx}: {e}")
        replacements.append((m.start(), m.end(), replacement))

    out = []
    cursor = 0
    for start, end, rep in replacements:
        out.append(markdown[cursor:start])
        out.append(rep)
        cursor = end
    out.append(markdown[cursor:])

    report = CropReport(
        detected=detected,
        cropped=cropped_count,
        failures=detected - cropped_count,
        errors=errors,
    )
    return "".join(out), report
