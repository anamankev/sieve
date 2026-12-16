from __future__ import annotations

import datetime as dt
import json

from sieve import filings, textread

SUB = {
    "name": "Acme Widgets Inc.",
    "formerNames": [{"name": "Acme Tools Corp"}],
    "filings": {
        "recent": {
            "accessionNumber": ["0001-24-000001", "0001-24-000002", "0001-24-000003", "0001-24-4"],
            "form": ["8-K", "8-K", "8-K/A", "10-Q"],
            "items": ["2.02,9.01", "5.02", "2.02", ""],
            "acceptanceDateTime": [
                "2024-05-01T20:05:00.000Z",
                "2024-05-02T12:00:00.000Z",
                "2024-05-03T12:00:00.000Z",
                "2024-05-04T12:00:00.000Z",
            ],
            "primaryDocument": ["a.htm", "b.htm", "c.htm", "d.htm"],
        },
        "files": [
            {
                "name": "CIK0000000001-submissions-001.json",
                "filingFrom": "2010-01-01",
                "filingTo": "2016-12-31",
            },
            {
                "name": "CIK0000000001-submissions-002.json",
                "filingFrom": "2017-01-01",
                "filingTo": "2019-12-31",
            },
        ],
    },
}


def test_only_original_item_202_8ks_in_the_window() -> None:
    ev = filings.earnings_events(SUB, dt.date(2017, 1, 3), dt.date(2026, 11, 30))
    assert [e["accession"] for e in ev] == ["0001-24-000001"]
    assert filings.earnings_events(SUB, dt.date(2025, 1, 1), dt.date(2026, 1, 1)) == []


def test_older_pages_are_read_only_when_they_reach_the_window() -> None:
    assert filings.older_pages(SUB, dt.date(2017, 1, 3)) == ["CIK0000000001-submissions-002.json"]


def test_exhibit_row_is_found_by_type() -> None:
    page = """<table><tr><th>Seq</th></tr>
    <tr><td>1</td><td>8-K</td><td><a href="/Archives/edgar/data/1/2/a8k.htm">a8k.htm</a></td>
        <td>8-K</td><td>30 KB</td></tr>
    <tr><td>2</td><td>PRESS RELEASE</td>
        <td><a href="/Archives/edgar/data/1/2/ex991.htm">ex991.htm</a></td>
        <td>EX-99.1</td><td>90 KB</td></tr></table>"""
    assert filings.exhibit_document(page) == "ex991.htm"
    assert filings.exhibit_document("<table></table>") is None


def test_clean_text_drops_markup_and_scripts() -> None:
    raw = (
        "<html><head><title>x</title></head><body><p>Revenue&nbsp;rose 12%</p>"
        "<script>var a=1;</script><div>EPS $1.10</div></body></html>"
    )
    assert filings.clean_text(raw) == "Revenue rose 12%\nEPS $1.10"


def test_mask_hides_names_stems_tickers_and_urls() -> None:
    text = (
        "Acme Widgets Inc. (NASDAQ: ACME) said Acme's revenue rose; see www.acme.com. "
        "Acme Tools Corp was its old name. ACMEX is another fund. Costs were $ACME-free."
    )
    out = filings.mask(text, ["Acme Widgets Inc.", "Acme Tools Corp"], ["acme"])
    assert "Acme" not in out and "acme.com" not in out
    assert "(NASDAQ: [ticker])" in out
    assert "ACMEX" in out  # a longer word that merely starts with the ticker is kept
    assert "revenue rose" in out
    gm = "General Motors sold cars; general costs fell."
    general = filings.mask(gm, ["General Motors Co"], [])
    assert general == "the Company sold cars; general costs fell."


def test_event_day_respects_the_close() -> None:
    s = [dt.date(2024, 5, 1), dt.date(2024, 5, 2), dt.date(2024, 5, 3), dt.date(2024, 5, 6)]
    # 16:05 New York on May 1 (20:05 UTC in daylight time): too late for May 1's close
    assert filings.event_day("2024-05-01T20:05:00.000Z", s) == dt.date(2024, 5, 2)
    # 08:00 New York before the open: usable at that day's close
    assert filings.event_day("2024-05-02T12:00:00.000Z", s) == dt.date(2024, 5, 2)
    # Friday after the close: next session is Monday
    assert filings.event_day("2024-05-03T21:00:00.000Z", s) == dt.date(2024, 5, 6)
    assert filings.event_day("2024-05-07T12:00:00.000Z", s) is None


def test_scores_parse_strictly() -> None:
    ok = textread.parse_scores('Sure: {"surprise": 2, "guidance": -1, "tone": 1, "reason": "beat"}')
    assert ok == {"surprise": 2, "guidance": -1, "tone": 1, "reason": "beat"}
    assert textread.parse_scores('{"surprise": 3, "guidance": 0, "tone": 0}') is None
    assert textread.parse_scores('{"surprise": 1.5, "guidance": 0, "tone": 0}') is None
    assert textread.parse_scores('{"surprise": true, "guidance": 0, "tone": 0}') is None
    assert textread.parse_scores('{"guidance": 0, "tone": 0}') is None
    assert textread.parse_scores("no json") is None


def test_reader_sees_masked_text_only() -> None:
    row = {
        "accession": "x",
        "text": "Acme Widgets Inc. reported record revenue. Visit acme.com.",
        "ids": json.dumps({"names": ["Acme Widgets Inc."], "tickers": ["ACME"]}),
    }
    msg = textread.user_message(row)
    assert "Acme" not in msg and "acme" not in msg and "record revenue" in msg
