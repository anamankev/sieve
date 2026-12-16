"""The LLM reader of decision 27: one fixed prompt, temperature 0, three bounded scores.

The prompt below was committed before the first release was read and is never tuned; its
SHA-256 is stored with every score so a changed prompt cannot pass for the registered one.
The reader sees only masked release text (filings.mask), never returns or dates beyond what
the release itself states.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
import time
from pathlib import Path

import polars as pl

from sieve import filings
from sieve.agent.nim import DEFAULT_MODEL, NimClient

log = logging.getLogger(__name__)

SYSTEM = """You are an equity analyst reading a company's quarterly earnings press release.
The company's name, ticker and website are hidden. Judge only from the text.

Return one JSON object and nothing else, with exactly these keys:
  "surprise": integer -2..2. How the reported results compare with what the release signals
      investors expected: -2 clearly worse (misses, declines, charges, shortfalls), 0 in line
      or unclear, 2 clearly better (beats, record results, strong growth, margin expansion).
  "guidance": integer -1, 0 or 1. -1 if the company lowers or withdraws its outlook, 1 if it
      raises its outlook, 0 if it reaffirms it or gives none.
  "tone": integer -2..2. Management's tone about the business from here on: -2 very
      negative, 0 neutral, 2 very positive.
  "reason": one short sentence naming the facts behind the scores."""

SCORE_KEYS = {"surprise": (-2, 2), "guidance": (-1, 1), "tone": (-2, 2)}
PROMPT_SHA = hashlib.sha256(SYSTEM.encode()).hexdigest()[:16]
OBJECT = re.compile(r"\{.*\}", re.S)
SCHEMA = {
    "accession": pl.Utf8, "surprise": pl.Int64, "guidance": pl.Int64, "tone": pl.Int64,
    "reason": pl.Utf8, "ok": pl.Boolean, "model": pl.Utf8, "prompt_sha": pl.Utf8,
}  # fmt: skip


def parse_scores(reply: str) -> dict[str, object] | None:
    """The three scores from a reply, or None when any is missing or out of range."""
    m = OBJECT.search(reply)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    out: dict[str, object] = {}
    for k, (lo, hi) in SCORE_KEYS.items():
        v = obj.get(k)
        if isinstance(v, bool) or not isinstance(v, int | float) or v != int(v):
            return None
        if not lo <= int(v) <= hi:
            return None
        out[k] = int(v)
    out["reason"] = str(obj.get("reason", ""))[:300]
    return out


def user_message(row: dict[str, str]) -> str:
    ids = json.loads(row["ids"])
    text = filings.mask(row["text"], ids["names"], ids["tickers"])[: filings.READ_CHARS]
    return f"Press release:\n\n{text}"


async def _read_all(
    rows: list[dict[str, str]], model: str, rpm: float, budget_s: float
) -> list[dict[str, object]]:
    client = NimClient(model, temperature=0.0)
    deadline = time.monotonic() + budget_s
    gap = 60.0 / rpm
    out: list[dict[str, object]] = []

    async def one(row: dict[str, str]) -> None:
        try:
            reply = await client(SYSTEM, user_message(row))
        except Exception as e:  # a failed call is retried on the next run
            log.warning("read failed for %s: %s", row["accession"], type(e).__name__)
            return
        s = parse_scores(reply)
        out.append(
            {
                "accession": row["accession"],
                **(s or {}),
                "ok": s is not None,
                "model": model,
                "prompt_sha": PROMPT_SHA,
            }
        )

    tasks = []
    for row in rows:
        if time.monotonic() > deadline:
            log.info("time budget reached; rerun to resume")
            break
        tasks.append(asyncio.create_task(one(row)))
        await asyncio.sleep(gap)
    await asyncio.gather(*tasks)
    return out


def read(
    texts: pl.DataFrame,
    out_dir: Path,
    *,
    model: str = DEFAULT_MODEL,
    rpm: float = 35.0,
    budget_s: float = 4 * 3600,
    chunk: int = 500,
) -> int:
    """Score every release not yet in out_dir (resumable), newest first, in chunk files."""
    out_dir.mkdir(parents=True, exist_ok=True)
    done = scores(out_dir)
    seen = set(done.filter(pl.col("ok"))["accession"].to_list()) if done.height else set()
    todo = texts.filter(~pl.col("accession").is_in(list(seen))).sort("accepted", descending=True)
    deadline = time.monotonic() + budget_s
    n = 0
    for start in range(0, todo.height, chunk):
        left = deadline - time.monotonic()
        if left <= 0:
            break
        part = todo.slice(start, chunk).to_dicts()
        got = asyncio.run(_read_all(part, model, rpm, left))
        if got:
            name = f"{int(time.time())}-{start:06d}.parquet"
            pl.DataFrame(got, schema=SCHEMA).write_parquet(out_dir / name)
            n += len(got)
        if len(got) < len(part) and time.monotonic() > deadline:
            break
    return n


def scores(out_dir: Path) -> pl.DataFrame:
    """Latest valid score per release (a later read of the same release replaces a failed one)."""
    files = sorted(out_dir.glob("*.parquet"))
    if not files:
        return pl.DataFrame(schema=SCHEMA)
    df = pl.concat([pl.read_parquet(f) for f in files])
    return df.sort("ok").unique("accession", keep="last")
