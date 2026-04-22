from __future__ import annotations

from pdf2md import url_guard


def test_find_urls_catches_image_and_text_links():
    md = (
        "![logo](https://a.example/x.png)\n"
        "See [docs](https://b.example/y).\n"
        "No link here.\n"
        "![](https://c.example/z.png)\n"
    )
    assert url_guard.find_urls(md) == [
        "https://a.example/x.png",
        "https://b.example/y",
        "https://c.example/z.png",
    ]


def test_audit_separates_missing_and_extra():
    md = "![a](https://x/1) [b](https://x/2)"
    report = url_guard.audit(md, ["https://x/2", "https://x/3"])
    assert report.missing == ["https://x/3"]
    assert report.extra == ["https://x/1"]


def test_neutralize_rewrites_hallucinated_image_link_to_figure():
    md = "![diagram](https://fake.example/img.png) and more"
    guarded, report = url_guard.neutralize(md, expected=[])
    assert guarded == "![diagram](figure) and more"
    assert report.extra == []  # after neutralize, nothing unexpected remains
    assert report.found == []


def test_neutralize_preserves_expected_urls():
    md = "![ok](https://real.example/logo.png) ![bad](https://fake.example/x.png)"
    guarded, _ = url_guard.neutralize(md, expected=["https://real.example/logo.png"])
    assert guarded == (
        "![ok](https://real.example/logo.png) ![bad](figure)"
    )


def test_neutralize_strips_hallucinated_text_link_to_plain_text():
    md = "See [the docs](https://fake.example/docs) for info."
    guarded, _ = url_guard.neutralize(md, expected=[])
    assert guarded == "See the docs for info."


def test_neutralize_reports_missing_urls():
    md = "No links here."
    _, report = url_guard.neutralize(md, expected=["https://real.example/x"])
    assert report.missing == ["https://real.example/x"]
    assert report.extra == []
