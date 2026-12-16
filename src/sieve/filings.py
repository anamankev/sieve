"""Point-in-time earnings releases: 8-K Item 2.02 filings and their EX-99.1 text, from EDGAR.

Sources (free, fair-access User-Agent from sec.contact()):
  https://data.sec.gov/submissions/CIK##########.json  every filing of a company, with the
      8-K items and the EDGAR acceptance time (older filings in extra pages it names);
  https://www.sec.gov/Archives/edgar/data/<cik>/<accession>/<accession>-index.htm  the
      filing's documents and their types, which locate the EX-99.1 press release.
Point in time: a release is usable from the first session whose close (16:00 New York) follows
its acceptance time. Decision 27 fixes the study design; this module only fetches and cleans.
"""

from __future__ import annotations

import datetime as dt
import html
import json
import logging
import re
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import httpx
import polars as pl

from sieve import sec

log = logging.getLogger(__name__)

SUBMISSIONS = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
ARCHIVE = "https://www.sec.gov/Archives/edgar/data/{cik}/{acc}/"
PAUSE = 0.125  # 8 requests a second, under the SEC's limit of 10
KEEP_CHARS = 20_000  # stored text; the reader sees the first READ_CHARS after masking
READ_CHARS = 8_000
NY = ZoneInfo("America/New_York")
CLOSE = dt.time(16, 0)
EXHIBIT = re.compile(r"^EX-99(\.0?1)?$", re.I)
ROW = re.compile(r"<tr[^>]*>(.*?)</tr>", re.S | re.I)
CELL = re.compile(r"<td[^>]*>(.*?)</td>", re.S | re.I)
HREF = re.compile(r'href="([^"]+)"', re.I)
TAG = re.compile(r"<[^>]+>")
SKIP = re.compile(r"<(script|style|head)[^>]*>.*?</\1>", re.S | re.I)
URL = re.compile(r"(https?://\S+|www\.\S+|\b[\w.-]+\.(com|net|org|io)\b)", re.I)
SUFFIX = re.compile(
    r"[,.]?\s+(inc|incorporated|corp|corporation|co|company|ltd|limited|plc|llc|lp|holdings?|"
    r"group|n\.?v|s\.?a|the)\.?$",
    re.I,
)


def earnings_events(sub: dict[str, Any], start: dt.date, end: dt.date) -> list[dict[str, str]]:
    """Original 8-Ks carrying Item 2.02, from one submissions page (the 'recent' block or a
    page of older filings: both are columns of equal-length lists)."""
    cols = sub["filings"]["recent"] if "filings" in sub else sub
    keys = ("accessionNumber", "form", "items", "acceptanceDateTime", "primaryDocument")
    if not all(k in cols for k in keys):
        return []
    out = []
    for acc, form, items, accepted, doc in zip(*(cols[k] for k in keys), strict=True):
        if form != "8-K" or "2.02" not in str(items).split(","):
            continue
        day = dt.date.fromisoformat(str(accepted)[:10])
        if start <= day <= end:
            out.append({"accession": acc, "accepted": accepted, "primary": doc})
    return out


def older_pages(sub: dict[str, Any], start: dt.date) -> list[str]:
    """Names of the extra submissions pages that can hold filings on or after start."""
    files = sub.get("filings", {}).get("files", [])
    return [f["name"] for f in files if dt.date.fromisoformat(f["filingTo"]) >= start]


def exhibit_document(index_html: str) -> str | None:
    """The press release's file name in a filing index: the EX-99.1 (or lone EX-99) row."""
    for row in ROW.findall(index_html):
        cells = CELL.findall(row)
        if len(cells) < 4:
            continue
        kind = TAG.sub("", cells[3]).strip()
        link = HREF.search(row)
        if EXHIBIT.match(kind) and link:
            return link.group(1).rsplit("/", 1)[-1]
    return None


def clean_text(raw: str) -> str:
    """Visible text of an HTML or plain-text exhibit, whitespace collapsed."""
    text = SKIP.sub(" ", raw)
    text = re.sub(r"<br\s*/?>|</(p|div|tr|li|h\d)>", "\n", text, flags=re.I)
    text = html.unescape(TAG.sub(" ", text)).replace("\xa0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    return re.sub(r"\s*\n\s*", "\n", text).strip()


def name_variants(names: Iterable[str]) -> list[str]:
    """Each name as filed and without its legal suffix ('Apple Inc.' and 'Apple'), longest
    first so a full name is masked before its stem; stems under four letters are dropped."""
    out: set[str] = set()
    for raw in names:
        n = re.sub(r"\s+", " ", raw.replace("/", " ")).strip(" ,.")
        if not n:
            continue
        out.add(n)
        stem = n
        while (s := SUFFIX.sub("", stem)) != stem:
            stem = s.strip(" ,.")
        if len(stem) >= 4:
            out.add(stem)
    return sorted(out, key=len, reverse=True)


COMMON_FIRST = frozenset(
    {
        "general",
        "american",
        "united",
        "first",
        "national",
        "international",
        "global",
        "new",
        "data",
        "applied",
        "advanced",
        "southern",
        "northern",
        "western",
        "eastern",
        "pacific",
        "atlantic",
        "central",
        "royal",
        "standard",
        "universal",
        "digital",
        "energy",
        "capital",
        "financial",
        "health",
        "medical",
        "premier",
        "select",
        "summit",
        "trans",
    }
)


def short_names(names: Iterable[str]) -> list[str]:
    """The first word of each name ('Acme' of 'Acme Widgets Inc.'), how releases usually call
    the firm; matched case-sensitively, and skipped when it is a common word."""
    out = set()
    for n in names:
        first = re.sub(r"[^\w&-]", " ", n).split()[:1]
        if first and len(first[0]) >= 4 and first[0].lower() not in COMMON_FIRST:
            out.add(first[0])
    return sorted(out, key=len, reverse=True)


def mask(text: str, names: Iterable[str], tickers: Iterable[str]) -> str:
    """Company names, tickers and web addresses replaced, so the reader cannot look the firm up
    in what it memorized; numbers and wording are kept (decision 27)."""
    names = list(names)
    text = URL.sub("[website]", text)
    for n in name_variants(names):
        text = re.sub(rf"(?<!\w){re.escape(n)}(?:'s)?(?!\w)", "the Company", text, flags=re.I)
    for t in sorted({t.upper() for t in tickers if t}, key=len, reverse=True):
        text = re.sub(rf"(?<![\w$]){re.escape(t)}(?!\w)", "[ticker]", text)
    for w in short_names(names):
        for form in {w.title(), w.upper(), w}:
            text = re.sub(rf"(?<!\w){re.escape(form)}(?:'s)?(?!\w)", "the Company", text)
    return text


def event_day(accepted: str, sessions: list[dt.date]) -> dt.date | None:
    """First session whose 16:00 New York close follows the acceptance time."""
    t = dt.datetime.fromisoformat(str(accepted).replace("Z", "+00:00"))
    if t.tzinfo is None:
        t = t.replace(tzinfo=dt.UTC)
    local = t.astimezone(NY)
    first = local.date() if local.time() < CLOSE else local.date() + dt.timedelta(days=1)
    for s in sessions:
        if s >= first:
            return s
    return None


def _get(client: httpx.Client, url: str) -> httpx.Response | None:
    """GET with backoff on throttling and server errors; None when the page is missing or
    keeps failing (one lost release is logged, never a crashed run)."""
    for attempt in range(6):
        try:
            r = client.get(url)
        except httpx.TransportError:
            time.sleep(2.0 * 2**attempt)
            continue
        time.sleep(PAUSE)
        if r.status_code == 404:
            return None
        if r.status_code in (403, 429) or r.status_code >= 500:
            time.sleep(2.0 * 2**attempt)
            continue
        if r.is_success:
            return r
        break
    log.warning("giving up on %s", url)
    return None


def download(
    ciks: dict[int, list[str]],
    out_dir: Path,
    start: dt.date,
    end: dt.date,
    budget_s: float = 4 * 3600,
) -> int:
    """Fetch every company's Item 2.02 releases into out_dir/<cik>.parquet (resumable).

    ciks maps each CIK to the tickers it filed under. A company file is written only when all
    its releases are fetched, so a stop at the time budget loses at most one company.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + budget_s
    n = 0
    with httpx.Client(timeout=60.0, headers={"User-Agent": sec.contact()}) as client:
        for cik, tickers in sorted(ciks.items()):
            target = out_dir / f"{cik}.parquet"
            if target.exists():
                continue
            if time.monotonic() > deadline:
                log.info("time budget reached; rerun to resume")
                break
            r = _get(client, SUBMISSIONS.format(cik=cik))
            if r is None:
                continue
            sub = r.json()
            names = [sub.get("name", "")] + [f.get("name", "") for f in sub.get("formerNames", [])]
            events = earnings_events(sub, start, end)
            for page in older_pages(sub, start):
                p = _get(client, f"https://data.sec.gov/submissions/{page}")
                if p is not None:
                    events += earnings_events(p.json(), start, end)
            rows = []
            for e in events:
                acc = e["accession"]
                base = ARCHIVE.format(cik=cik, acc=acc.replace("-", ""))
                idx = _get(client, f"{base}{acc}-index.htm")
                doc = exhibit_document(idx.text) if idx is not None else None
                if doc is None:
                    continue
                d = _get(client, base + doc)
                if d is None:
                    continue
                text = clean_text(d.content.decode("utf-8", "replace"))[:KEEP_CHARS]
                rows.append({"cik": cik, **e, "document": doc, "text": text})
            df = pl.DataFrame(
                rows,
                schema={
                    "cik": pl.Int64, "accession": pl.Utf8, "accepted": pl.Utf8,
                    "primary": pl.Utf8, "document": pl.Utf8, "text": pl.Utf8,
                },
            ).with_columns(
                pl.lit(json.dumps({"names": names, "tickers": sorted(set(tickers))})).alias("ids")
            )  # fmt: skip
            tmp = target.with_suffix(".tmp")
            df.write_parquet(tmp)
            tmp.replace(target)
            n += df.height
    return n


def read(out_dir: Path) -> pl.DataFrame:
    """Every fetched release: cik, accession, accepted, document, text, ids (names, tickers)."""
    frames = [pl.read_parquet(f) for f in sorted(out_dir.glob("*.parquet"))]
    frames = [f for f in frames if not f.is_empty()]
    return pl.concat(frames) if frames else pl.DataFrame()
