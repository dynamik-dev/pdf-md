from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import NamedTuple

from pdf2md.url_guard import find_urls


# ---------------------------------------------------------------------------
# Defect detection
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Defect:
    kind: str
    detail: str
    # `line` is None for document-wide defects (e.g. excessive_escaping) that
    # don't map to a single source line.
    line: int | None = None


_PIPE_TABLE_LINE_RE = re.compile(r"^\s*\|.*\|\s*$")
_SEPARATOR_CELL_RE = re.compile(r"^\s*:?-{3,}:?\s*$")
# Inline TeX-style math; deliberately conservative to avoid matching bare
# "$50 ... $5" prose where money happens to bookend a sentence.
_INLINE_MATH_RE = re.compile(r"\$\\?[A-Za-z][^$\n]*\$")
# Single-character escapes that are almost never required in markdown body
# text. Backslash-period and backslash-bracket are common and legitimate so
# they are intentionally excluded.
_UNNEEDED_ESCAPE_RE = re.compile(r"\\[\$\+\(\)\=\<\>]|\\\*\\\*")
_EXCESSIVE_ESCAPE_THRESHOLD = 3
_WIDE_TABLE_THRESHOLD = 7

_INVENTED_FENCE_HINT_RE = re.compile(r"\|.*\|")
_BOLD_INSIDE_FENCE_RE = re.compile(r"\*\*[^*\n]+\*\*")


def _split_cells(row: str) -> list[str]:
    stripped = row.strip()
    if stripped.startswith("|"):
        stripped = stripped[1:]
    if stripped.endswith("|"):
        stripped = stripped[:-1]
    return [c.strip() for c in stripped.split("|")]


def _is_separator_row(row: str) -> bool:
    cells = _split_cells(row)
    return bool(cells) and all(_SEPARATOR_CELL_RE.match(c or "") for c in cells)


class _PipeTable(NamedTuple):
    header_line_index: int  # 0-based; +1 for 1-based line numbers
    header_cells: list[str]
    separator_line_index: (
        int | None
    )  # None if header was not followed by a valid separator
    separator_cells: list[str]  # empty list if no separator
    body_line_indices: list[int]  # 0-based indices of body rows (empty if no separator)
    body_cell_counts: list[int]  # parallel to body_line_indices


def _iter_pipe_tables(lines: list[str]) -> Iterator[_PipeTable]:
    """Single source of truth for walking pipe tables in markdown.

    Both _scan_pipe_tables (defect detection) and _table_shapes (cardinality
    accounting) consume this so the structure-detection logic lives in one place.
    """
    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        if not _PIPE_TABLE_LINE_RE.match(line):
            i += 1
            continue

        header_cells = _split_cells(line)
        # A real pipe table header has at least two cells.
        if len(header_cells) < 2:
            i += 1
            continue

        next_line = lines[i + 1] if i + 1 < n else ""
        if not _PIPE_TABLE_LINE_RE.match(next_line) or not _is_separator_row(next_line):
            yield _PipeTable(
                header_line_index=i,
                header_cells=header_cells,
                separator_line_index=None,
                separator_cells=[],
                body_line_indices=[],
                body_cell_counts=[],
            )
            i += 1
            continue

        sep_cells = _split_cells(next_line)
        j = i + 2
        body_indices: list[int] = []
        body_counts: list[int] = []
        while j < n and _PIPE_TABLE_LINE_RE.match(lines[j]):
            body_indices.append(j)
            body_counts.append(len(_split_cells(lines[j])))
            j += 1

        yield _PipeTable(
            header_line_index=i,
            header_cells=header_cells,
            separator_line_index=i + 1,
            separator_cells=sep_cells,
            body_line_indices=body_indices,
            body_cell_counts=body_counts,
        )
        i = j


def _scan_pipe_tables(lines: list[str]) -> list[Defect]:
    defects: list[Defect] = []
    for table in _iter_pipe_tables(lines):
        header_line_no = table.header_line_index + 1

        if table.separator_line_index is None:
            defects.append(
                Defect(
                    kind="malformed_table",
                    detail="header row not followed by a separator row",
                    line=header_line_no,
                )
            )
            continue

        if len(table.separator_cells) != len(table.header_cells):
            defects.append(
                Defect(
                    kind="malformed_table",
                    detail=(
                        f"header has {len(table.header_cells)} columns but separator has "
                        f"{len(table.separator_cells)}"
                    ),
                    line=header_line_no,
                )
            )

        if len(table.header_cells) > _WIDE_TABLE_THRESHOLD:
            defects.append(
                Defect(
                    kind="wide_table",
                    detail=f"table has {len(table.header_cells)} columns",
                    line=header_line_no,
                )
            )

        for body_idx, body_count in zip(
            table.body_line_indices, table.body_cell_counts, strict=True
        ):
            if body_count > len(table.header_cells):
                defects.append(
                    Defect(
                        kind="malformed_table",
                        detail=(
                            f"row has {body_count} cells, more than header's "
                            f"{len(table.header_cells)}"
                        ),
                        line=body_idx + 1,
                    )
                )

    return defects


def _scan_inline_math(lines: list[str]) -> list[Defect]:
    defects: list[Defect] = []
    in_fence = False
    for idx, line in enumerate(lines, start=1):
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        for match in _INLINE_MATH_RE.finditer(line):
            defects.append(
                Defect(
                    kind="latex_artifact",
                    detail=f"inline TeX math {match.group(0)!r}",
                    line=idx,
                )
            )
    return defects


def _scan_excessive_escaping(markdown: str) -> list[Defect]:
    matches = _UNNEEDED_ESCAPE_RE.findall(markdown)
    if len(matches) <= _EXCESSIVE_ESCAPE_THRESHOLD:
        return []
    return [
        Defect(
            kind="excessive_escaping",
            detail=f"{len(matches)} unneeded backslash escapes",
            line=None,
        )
    ]


def _scan_invented_fences(lines: list[str]) -> list[Defect]:
    defects: list[Defect] = []
    in_fence = False
    fence_start: int | None = None
    fence_lines: list[str] = []
    for idx, line in enumerate(lines, start=1):
        stripped = line.lstrip()
        if stripped.startswith("```"):
            if in_fence:
                if _looks_like_invented_fence(fence_lines):
                    defects.append(
                        Defect(
                            kind="invented_code_fence",
                            detail="code fence wraps markdown/table content",
                            line=fence_start,
                        )
                    )
                in_fence = False
                fence_start = None
                fence_lines = []
            else:
                in_fence = True
                fence_start = idx
                fence_lines = []
            continue
        if in_fence:
            fence_lines.append(line)
    return defects


def _looks_like_invented_fence(fence_lines: list[str]) -> bool:
    if not fence_lines:
        return False
    body = "\n".join(fence_lines)
    has_pipes = any(_INVENTED_FENCE_HINT_RE.search(ln) for ln in fence_lines)
    has_bold = bool(_BOLD_INSIDE_FENCE_RE.search(body))
    return has_pipes or has_bold


def detect_defects(markdown: str) -> list[Defect]:
    """Find structural and stylistic problems in `markdown`."""
    lines = markdown.splitlines()
    defects: list[Defect] = []
    defects.extend(_scan_pipe_tables(lines))
    defects.extend(_scan_inline_math(lines))
    defects.extend(_scan_excessive_escaping(markdown))
    defects.extend(_scan_invented_fences(lines))
    return defects


# ---------------------------------------------------------------------------
# Fact extractors
# ---------------------------------------------------------------------------


# We capture the numeric value, not unit/range/accounting forms — the
# cardinality gate cares only that the number itself survives cleanup.
_CURRENCY_RE = re.compile(
    r"(?:(?:USD|CAD|EUR|GBP|AUD|JPY|CHF)\s?\d[\d,]*(?:\.\d+)?"
    r"|[\$€£¥]\s?\d[\d,]*(?:\.\d+)?)"
)
_PERCENT_RE = re.compile(r"\d+(?:\.\d+)?\s?%")
_DATE_PATTERNS = [
    re.compile(r"\b\d{4}-\d{2}-\d{2}\b"),
    re.compile(r"\b\d{1,2}/\d{1,2}/\d{2,4}\b"),
    re.compile(
        r"\b(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
        r"Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|"
        r"Dec(?:ember)?)\.?\s+\d{1,2},?\s+\d{2,4}\b"
    ),
    re.compile(
        r"\b\d{1,2}\s+(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|"
        r"Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|"
        r"Nov(?:ember)?|Dec(?:ember)?)\.?\s+\d{2,4}\b"
    ),
]
_PHONE_PATTERNS = [
    re.compile(r"\(\d{3}\)\s?\d{3}[\s.-]\d{4}"),
    re.compile(r"\b\d{3}[\s.-]\d{3}[\s.-]\d{4}\b"),
    re.compile(r"\+\d{1,3}[\s.-]?\d{2,4}[\s.-]?\d{2,4}[\s.-]?\d{2,4}"),
]
_EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
_CODE_RE = re.compile(r"\b[A-Z][A-Z0-9]*(?:-[A-Z0-9]+)*\b")
_CODE_IGNORE = frozenset(
    {
        "THE",
        "AND",
        "FOR",
        "WITH",
        "FROM",
        "THIS",
        "THAT",
        "YOUR",
        "OUR",
        "ALL",
        "ANY",
        "WHEN",
        "SECTION",
        "PAGE",
        "NOTE",
        "URL",
        "HTTP",
        "HTTPS",
        "WIFI",
        "PDF",
        "HTML",
        "JSON",
        "API",
        "OK",
        "YES",
        "NO",
        "USA",
        "USD",
        "CAD",
        "EUR",
        "GBP",
        "AUD",
        "JPY",
        "CHF",
        "CEO",
        "CTO",
        "CFO",
        "FAQ",
        "TODO",
        "FIXME",
        # 3-letter English words that pass the floor but aren't codes.
        "WHO",
        "NOT",
        "BUT",
        "NEW",
        "OLD",
        "BIG",
        "RUN",
        "GET",
        "SEE",
        "USE",
        "LET",
        "SET",
        "OUT",
        "TOP",
        "END",
        "WAY",
        "DAY",
        "MAY",
        "CAN",
        "WAS",
        "HAS",
        "HAD",
        "ARE",
        "WHY",
        "HOW",
        "WHAT",
        "MEN",
        "BOY",
        "MAN",
        "ONE",
        "TWO",
        "TEN",
        "FAR",
        "LOW",
        "OWN",
        "ASK",
        "SAY",
        "HER",
        "HIM",
        "HIS",
        "YOU",
        "MUST",
        "WILL",
        "WANT",
        "GIRL",
    }
)
# Curated list of well-known telecom/carrier codes that fail the digit/hyphen
# rule (pure-letter acronyms or mixed-case). We drop the floor to 3 chars to
# catch real codes like EPP/SIM/IMEI; this list rescues the few that still
# don't trigger the rule. Matched case-insensitively, returned in canonical case.
_CURATED_CODES = (
    "EPP",
    "BYOD",
    "SIM",
    "eSIM",
    "IMEI",
    "MEID",
    "5G",
    "4G",
    "LTE",
    "VoLTE",
    "VoWiFi",
)
_CURATED_CODES_LOWER = {c.lower(): c for c in _CURATED_CODES}
_CURATED_CODE_RE = re.compile(
    r"\b(" + "|".join(re.escape(c) for c in _CURATED_CODES) + r")\b",
    re.IGNORECASE,
)
_UNITS_RE = re.compile(
    r"\b\d+(?:\.\d+)?\s?(?:GB|MB|TB|KB|GHz|MHz|kHz|Hz|kg|lb|oz|cm|mm|km|m|"
    r"min|hrs?|hours?|sec|days?|weeks?|months?|years?|G)\b"
)
# Keep image-target capture permissive: URLs, local paths, "figure", whatever.
_IMAGE_REF_RE = re.compile(r"!\[[^\]]*\]\(([^)\s]+)\)")


def _sorted_unique(items: list[str]) -> list[str]:
    return sorted(set(items))


def find_currency(text: str) -> list[str]:
    return _sorted_unique([m.group(0) for m in _CURRENCY_RE.finditer(text)])


def find_percentages(text: str) -> list[str]:
    return _sorted_unique([m.group(0) for m in _PERCENT_RE.finditer(text)])


def find_dates(text: str) -> list[str]:
    found: list[str] = []
    for pattern in _DATE_PATTERNS:
        found.extend(m.group(0) for m in pattern.finditer(text))
    return _sorted_unique(found)


def find_phone_numbers(text: str) -> list[str]:
    found: list[str] = []
    for pattern in _PHONE_PATTERNS:
        found.extend(m.group(0) for m in pattern.finditer(text))
    # Drop matches that look like dates (e.g. "2024-04-28") to avoid double-
    # counting between extractors.
    date_hits = set()
    for pattern in _DATE_PATTERNS:
        date_hits.update(m.group(0) for m in pattern.finditer(text))
    return _sorted_unique([f for f in found if f not in date_hits])


def find_emails(text: str) -> list[str]:
    return _sorted_unique([m.group(0) for m in _EMAIL_RE.finditer(text)])


def find_codes(text: str) -> list[str]:
    # Floor at 3 chars (vs. 4) so real short codes like EPP/SIM/IMEI are caught;
    # the ignorelist filters out the 3-letter English false positives that adds.
    found = []
    for match in _CODE_RE.finditer(text):
        token = match.group(0)
        if len(token) < 3 or len(token) > 12:
            continue
        if token in _CODE_IGNORE:
            continue
        # Require either a digit or a hyphen — pure all-caps words are not
        # codes for our purposes.
        if not (any(ch.isdigit() for ch in token) or "-" in token):
            continue
        found.append(token)
    # Curated rescue: codes that don't pass the digit/hyphen rule (pure-letter
    # acronyms like EPP, mixed-case like eSIM). Normalize to canonical case.
    for match in _CURATED_CODE_RE.finditer(text):
        canonical = _CURATED_CODES_LOWER[match.group(0).lower()]
        found.append(canonical)
    return _sorted_unique(found)


def find_numbers_with_units(text: str) -> list[str]:
    return _sorted_unique([m.group(0) for m in _UNITS_RE.finditer(text)])


def find_image_refs(text: str) -> list[str]:
    return _sorted_unique([m.group(1) for m in _IMAGE_REF_RE.finditer(text)])


# ---------------------------------------------------------------------------
# Cardinality comparison
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CategoryDiff:
    before: list[str]
    after: list[str]
    dropped: list[str]
    added: list[str]


@dataclass(frozen=True)
class CardinalityReport:
    urls: CategoryDiff
    currency: CategoryDiff
    percentages: CategoryDiff
    dates: CategoryDiff
    phones: CategoryDiff
    emails: CategoryDiff
    codes: CategoryDiff
    numbers_with_units: CategoryDiff
    image_refs: CategoryDiff
    table_row_counts_before: list[int] = field(default_factory=list)
    table_row_counts_after: list[int] = field(default_factory=list)
    table_column_counts_before: list[int] = field(default_factory=list)
    table_column_counts_after: list[int] = field(default_factory=list)


_HIGH_VALUE_CATEGORIES = (
    "urls",
    "currency",
    "dates",
    "percentages",
    "codes",
    "image_refs",
)


def _diff(before: list[str], after: list[str]) -> CategoryDiff:
    bset = set(before)
    aset = set(after)
    return CategoryDiff(
        before=sorted(bset),
        after=sorted(aset),
        dropped=sorted(bset - aset),
        added=sorted(aset - bset),
    )


def _table_shapes(markdown: str) -> tuple[list[int], list[int]]:
    """Return (body_row_counts, column_counts) for each well-formed pipe table."""
    rows: list[int] = []
    cols: list[int] = []
    for table in _iter_pipe_tables(markdown.splitlines()):
        # Only count tables with a valid separator — matches prior behavior.
        if table.separator_line_index is None:
            continue
        rows.append(len(table.body_line_indices))
        cols.append(len(table.header_cells))
    return rows, cols


def cardinality_diff(before: str, after: str) -> CardinalityReport:
    """Compare extractable facts between two versions of a markdown document."""
    rows_b, cols_b = _table_shapes(before)
    rows_a, cols_a = _table_shapes(after)
    return CardinalityReport(
        urls=_diff(find_urls(before), find_urls(after)),
        currency=_diff(find_currency(before), find_currency(after)),
        percentages=_diff(find_percentages(before), find_percentages(after)),
        dates=_diff(find_dates(before), find_dates(after)),
        phones=_diff(find_phone_numbers(before), find_phone_numbers(after)),
        emails=_diff(find_emails(before), find_emails(after)),
        codes=_diff(find_codes(before), find_codes(after)),
        numbers_with_units=_diff(
            find_numbers_with_units(before), find_numbers_with_units(after)
        ),
        image_refs=_diff(find_image_refs(before), find_image_refs(after)),
        table_row_counts_before=rows_b,
        table_row_counts_after=rows_a,
        table_column_counts_before=cols_b,
        table_column_counts_after=cols_a,
    )


def is_acceptable(report: CardinalityReport) -> bool:
    """True iff no high-value fact category lost any fact."""
    for name in _HIGH_VALUE_CATEGORIES:
        diff: CategoryDiff = getattr(report, name)
        if diff.dropped:
            return False
    return True
