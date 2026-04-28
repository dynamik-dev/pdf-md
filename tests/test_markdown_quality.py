from __future__ import annotations

from pdf2md import markdown_quality as mq


# ---------------------------------------------------------------------------
# Defect detection
# ---------------------------------------------------------------------------


def test_detect_well_formed_table_yields_no_defects():
    md = (
        "Intro paragraph.\n\n"
        "| Name | Price |\n"
        "|------|-------|\n"
        "| A    | $10   |\n"
        "| B    | $20   |\n"
    )
    assert mq.detect_defects(md) == []


def test_detect_malformed_table_missing_separator():
    md = "| Name | Price |\n| A    | $10   |\n| B    | $20   |\n"
    kinds = [d.kind for d in mq.detect_defects(md)]
    assert "malformed_table" in kinds


def test_detect_malformed_table_column_count_mismatch():
    md = "| A | B | C |\n|---|---|\n| 1 | 2 | 3 |\n"
    defects = [d for d in mq.detect_defects(md) if d.kind == "malformed_table"]
    assert defects
    assert any("3" in d.detail and "2" in d.detail for d in defects)


def test_detect_malformed_table_body_row_too_wide():
    md = "| A | B |\n|---|---|\n| 1 | 2 | 3 |\n"
    defects = [d for d in mq.detect_defects(md) if d.kind == "malformed_table"]
    assert any("3 cells" in d.detail for d in defects)


def test_detect_wide_table_flagged_when_over_seven_columns():
    md = (
        "| a | b | c | d | e | f | g | h |\n"
        "|---|---|---|---|---|---|---|---|\n"
        "| 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |\n"
    )
    kinds = [d.kind for d in mq.detect_defects(md)]
    assert "wide_table" in kinds


def test_detect_wide_table_not_flagged_at_seven_columns():
    md = (
        "| a | b | c | d | e | f | g |\n"
        "|---|---|---|---|---|---|---|\n"
        "| 1 | 2 | 3 | 4 | 5 | 6 | 7 |\n"
    )
    kinds = [d.kind for d in mq.detect_defects(md)]
    assert "wide_table" not in kinds


def test_detect_excessive_escaping_flagged():
    md = "Price was \\$10 and \\$20 and \\$30 and \\$40."
    kinds = [d.kind for d in mq.detect_defects(md)]
    assert "excessive_escaping" in kinds


def test_detect_minimal_escaping_not_flagged():
    md = "Price was \\$10 only."
    kinds = [d.kind for d in mq.detect_defects(md)]
    assert "excessive_escaping" not in kinds


def test_detect_latex_artifact_flags_inline_math():
    md = "Resolution is 1920 $\\times$ 1080 pixels."
    defects = [d for d in mq.detect_defects(md) if d.kind == "latex_artifact"]
    assert defects
    assert "times" in defects[0].detail


def test_detect_latex_artifact_ignores_currency_in_prose():
    md = "Cost is $10 today and not on sale."
    kinds = [d.kind for d in mq.detect_defects(md)]
    assert "latex_artifact" not in kinds


def test_detect_invented_code_fence_with_table_inside():
    md = (
        "Here is data:\n"
        "```\n"
        "| Name | Price |\n"
        "|------|-------|\n"
        "| A    | $10   |\n"
        "```\n"
    )
    kinds = [d.kind for d in mq.detect_defects(md)]
    assert "invented_code_fence" in kinds


def test_detect_invented_code_fence_with_bold_inside():
    md = "```\nThis is **bold prose** that should not be in a code block.\n```\n"
    kinds = [d.kind for d in mq.detect_defects(md)]
    assert "invented_code_fence" in kinds


def test_detect_real_code_fence_not_flagged():
    md = "Run this:\n```python\ndef hello():\n    return 42\n```\n"
    kinds = [d.kind for d in mq.detect_defects(md)]
    assert "invented_code_fence" not in kinds


# ---------------------------------------------------------------------------
# Fact extractors
# ---------------------------------------------------------------------------


def test_find_currency_handles_symbols_and_codes():
    md = "Price: $1,299.99 or €20 or USD 50 or no money here."
    found = mq.find_currency(md)
    assert "$1,299.99" in found
    assert "€20" in found
    assert "USD 50" in found


def test_find_currency_returns_empty_on_no_match():
    assert mq.find_currency("nothing to see here") == []


def test_find_percentages():
    md = "Up 5% and down 12.5 % year over year."
    found = mq.find_percentages(md)
    assert "5%" in found
    assert "12.5 %" in found


def test_find_dates_multiple_formats():
    md = "Released 2025-04-28. Also April 28, 2025 and 4/28/2025 and 28 Apr 2025."
    found = mq.find_dates(md)
    assert "2025-04-28" in found
    assert "4/28/2025" in found
    assert any("April 28" in d for d in found)
    assert any("28 Apr" in d for d in found)


def test_find_phone_numbers_filters_dates():
    md = "Call (555) 123-4567 or +44 20 7946 0958. Born 2025-04-28."
    found = mq.find_phone_numbers(md)
    assert "(555) 123-4567" in found
    assert any("+44" in p for p in found)
    assert "2025-04-28" not in found


def test_find_emails():
    md = "Reach me at chris@arter.dev or support+help@example.co.uk."
    found = mq.find_emails(md)
    assert "chris@arter.dev" in found
    assert "support+help@example.co.uk" in found


def test_find_codes_filters_common_words():
    md = "Use SAVE20 or PROMO50 at checkout. Or SKU-12345. THE AND FOR are not codes."
    found = mq.find_codes(md)
    assert "SAVE20" in found
    assert "PROMO50" in found
    assert "SKU-12345" in found
    assert "THE" not in found
    assert "AND" not in found


def test_find_codes_catches_short_telecom_acronyms():
    md = "With EPP discount on IMEI 350123456789012"
    found = mq.find_codes(md)
    assert "EPP" in found
    assert "IMEI" in found


def test_find_codes_preserves_canonical_case_for_curated_codes():
    md = "Switch to eSIM activation"
    found = mq.find_codes(md)
    assert "eSIM" in found


def test_find_codes_curated_match_is_case_insensitive():
    md = "ESIM and esim should both normalize"
    found = mq.find_codes(md)
    assert "eSIM" in found
    # No lowercase or uppercase variant should leak through
    assert "ESIM" not in found
    assert "esim" not in found


def test_find_codes_skips_common_three_letter_words():
    md = "THE WHO sang NEW songs and got OLD."
    found = mq.find_codes(md)
    assert "THE" not in found
    assert "WHO" not in found
    assert "NEW" not in found
    assert "OLD" not in found


def test_find_codes_byod_and_other_curated_pure_letter_codes():
    md = "BYOD program with SIM card and 5G coverage."
    found = mq.find_codes(md)
    assert "BYOD" in found
    assert "SIM" in found
    assert "5G" in found


def test_find_numbers_with_units():
    md = "Carries 100 GB storage, 5G radio, runs for 2 hours, weighs 1.2 kg."
    found = mq.find_numbers_with_units(md)
    assert any("100 GB" == f or "100GB" == f for f in found)
    assert any("2 hours" in f for f in found)
    assert any("kg" in f for f in found)


def test_find_image_refs_returns_targets():
    md = (
        "![chart](figure)\n![logo](https://example.com/logo.png)\n![](local/path.png)\n"
    )
    found = mq.find_image_refs(md)
    assert "figure" in found
    assert "https://example.com/logo.png" in found
    assert "local/path.png" in found


# ---------------------------------------------------------------------------
# Cardinality comparison
# ---------------------------------------------------------------------------


def test_cardinality_diff_detects_dropped_currency():
    before = "Plans: $10/mo, $20/mo, $50/mo."
    after = "Plans: $10/mo and $20/mo."
    report = mq.cardinality_diff(before, after)
    assert "$50" in report.currency.dropped


def test_cardinality_diff_detects_dropped_url():
    before = "See [docs](https://a.example/x)."
    after = "See the docs."
    report = mq.cardinality_diff(before, after)
    assert "https://a.example/x" in report.urls.dropped


def test_cardinality_diff_detects_added_facts():
    before = "Use SAVE20 at checkout."
    after = "Use SAVE20 or PROMO50 at checkout."
    report = mq.cardinality_diff(before, after)
    assert "PROMO50" in report.codes.added
    assert report.codes.dropped == []


def test_cardinality_diff_table_shape_counts():
    before = "| A | B |\n|---|---|\n| 1 | 2 |\n| 3 | 4 |\n"
    after = "| A | B |\n|---|---|\n| 1 | 2 |\n"
    report = mq.cardinality_diff(before, after)
    assert report.table_row_counts_before == [2]
    assert report.table_row_counts_after == [1]
    assert report.table_column_counts_before == [2]


def test_is_acceptable_false_when_high_value_fact_dropped():
    before = "Pricing: $50 with code SAVE20."
    after = "Pricing details available on request."
    report = mq.cardinality_diff(before, after)
    assert mq.is_acceptable(report) is False


def test_is_acceptable_true_when_only_low_value_changed():
    before = "Use SAVE20. Phone: (555) 123-4567. Speed: 100 GB."
    after = "Use SAVE20. Speed: 100 GB."
    report = mq.cardinality_diff(before, after)
    # Phone is not a high-value category per the spec; this should still pass.
    assert mq.is_acceptable(report) is True


def test_is_acceptable_true_on_identical_inputs():
    md = "Use SAVE20 to save $10 by 2025-04-28. ![pic](figure)"
    report = mq.cardinality_diff(md, md)
    assert mq.is_acceptable(report) is True
