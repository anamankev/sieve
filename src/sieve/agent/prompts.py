# SPDX-FileCopyrightText: Copyright (c) 2023-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Modified for sieve, 2026: the model now writes formulas in sieve's expression language
# instead of Python, sees only rounded dev-period aggregates, and gets parse errors back.
"""Prompts for the signal agent, and parsing of its replies.

Nothing here touches data. Every number a prompt carries comes from `Score.for_prompt()` or
from the static operator reference, and `assert_prompt_safe` checks that before sending.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass

from sieve import dsl
from sieve.ops import describe_operators
from sieve.research import DEV_MIN_NET_SHARPE, DEV_MIN_T

NO_THINK_INSTRUCTION = "detailed thinking off"  # Nemotron switch (upstream llm_utils)
MAX_PROMPT_CHARS = 12_000  # operator reference + history; well inside the model context
MAX_PROMPT_NUMBERS = 600  # windows, constants and rounded aggregates; a data dump has far more
MAX_DECIMALS = 4  # aggregates are rounded to at most 4 decimals before they reach a prompt

SYSTEM = (
    "You are a quantitative researcher designing daily cross-sectional trading signals. "
    "A higher signal value means you expect a higher return over the next week relative to "
    "the other assets in the universe. You never see data, only aggregate scores of your "
    "past formulas."
)

FIELD_NOTES = {
    "open": "split-adjusted open",
    "high": "split-adjusted high",
    "low": "split-adjusted low",
    "close": "split-adjusted close (total-return index)",
    "returns": "daily total return",
    "turnover": "shares traded / shares outstanding",
    "dollar_volume": "close x shares traded",
    "mktcap": "market capitalization in dollars",
    "spread": "estimated proportional bid-ask spread",
    "volatility": "trailing daily return volatility",
    "adv": "trailing average daily dollar volume",
    "trades": "number of trades in the day",
    "taker_buy_ratio": "share of traded volume initiated by buyers (order-flow imbalance)",
    "funding": "sum of the day's perpetual funding rates (longs pay shorts when positive); "
    "returns already net it out",
    "basis": "perpetual price / spot price - 1 at the close",
    "book_to_market": "book equity / market cap (latest filing, usable the day after filing)",
    "earnings_yield": "annual net income / market cap",
    "sales_to_price": "annual revenue / market cap",
    "gross_profitability": "annual gross profit / total assets",
    "roe": "annual net income / book equity",
    "accruals": "(annual net income - operating cash flow) / total assets",
    "leverage": "total liabilities / total assets",
    "asset_growth": "total assets / prior fiscal year's total assets - 1",
    "sue": "standardized unexpected earnings of the latest 10-Q: EPS minus EPS a year earlier, "
    "over the std of the prior 8 such changes (over price if history is short); "
    "empty once a 10-K is the latest filing",
    "days_since_filing": "trading days since the latest 10-Q/10-K became usable (0 = first day)",
    "short_volume_ratio": "short-sale volume / total volume (FINRA) of the previous session",
}


_SMART: dict[str, str | int | None] = {"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"'}
_QUOTES = str.maketrans(_SMART)


@dataclass(frozen=True)
class Proposal:
    name: str
    formula: str
    hypothesis: str


class UnsafePromptError(RuntimeError):
    pass


def assert_prompt_safe(text: str) -> None:
    """Reject anything that looks like data: too long, too many numbers, or too precise."""
    if len(text) > MAX_PROMPT_CHARS:
        raise UnsafePromptError(f"prompt longer than {MAX_PROMPT_CHARS} characters")
    numbers = _NUMBER.findall(text)
    if len(numbers) > MAX_PROMPT_NUMBERS:
        raise UnsafePromptError(f"prompt carries {len(numbers)} numbers")
    for n in numbers:
        if "e" in n.lower() or ("." in n and len(n.split(".")[1]) > MAX_DECIMALS):
            raise UnsafePromptError(f"number {n} is more precise than a rounded aggregate")


_NUMBER = re.compile(r"-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")


def mask_precise(text: str) -> str:
    """Replace over-precise numbers in model-written text (rejected formulas) with <const>.

    The prompt guard rejects such numbers because data could hide in them; echoing the model's
    own constant back is harmless, but masking keeps the guard strict for everything else.
    """

    def sub(m: re.Match[str]) -> str:
        n = m.group(0)
        precise = "e" in n.lower() or ("." in n and len(n.split(".")[1]) > MAX_DECIMALS)
        return "<const>" if precise else n

    return _NUMBER.sub(sub, text)


def build_prompt(
    n_signals: int,
    history: Sequence[dict[str, float | str]],
    rejected: Sequence[tuple[str, str]],
    theme: str,
    *,
    fields: frozenset[str] = frozenset(dsl.FIELDS),
    universe: str = "the 1,000 largest US common stocks by prior-day market cap",
    quantile: float = 0.1,
    overexplored: tuple[Sequence[tuple[str, int]], Sequence[str]] = ((), ()),
) -> str:
    """history: `Score.for_prompt()` views, best first. rejected: (formula, reason) pairs."""
    field_list = "\n".join(f"- {f}: {FIELD_NOTES[f]}" for f in dsl.FIELDS if f in fields)
    hist = "\n".join(mask_precise(json.dumps(h, sort_keys=True)) for h in history) or "(none yet)"
    rej = (
        "\n".join(f"- {mask_precise(f)}  ->  {mask_precise(why)}" for f, why in rejected)
        or "(none)"
    )
    novelty_note = _novelty_note(*overexplored)
    gate_t, gate_sr = DEV_MIN_T, DEV_MIN_NET_SHARPE
    pct = round(100 * quantile)
    return f"""Propose {n_signals} new signals. Theme: {theme}

UNIVERSE: {universe}

FIELDS (daily, per asset):
{field_list}

OPERATORS (windows are integer days, 1 to 252; cross-sectional operators use the day's universe):
{describe_operators()}
Arithmetic: + - * / and comparisons > < (1.0 when true, 0.0 when false). Unary minus flips a signal.

RULES
- Use only the fields and operators above; window arguments must be literal integers.
- Every value on day t may use data up to day t only. There is no way to look ahead.
- At most 40 nodes and depth 8. Simple, economically motivated formulas generalize best.
- Scores below are from the development period. Net Sharpe is after spread and impact costs,
  so high-turnover ideas need a large edge. Do not resubmit a formula already scored.
- A formula is kept only if hac_t_5d >= {gate_t} AND net_sharpe > {gate_sr}. Mean IC alone is not
  enough: the backtest buys the top {pct}% and shorts the bottom {pct}% equally weighted, so a
  few extreme movers can make gross Sharpe disagree with IC. If they disagree, the tails go the
  other way; change the idea rather than only flipping its sign.

YOUR SCORED FORMULAS (best first; mean IC is the daily rank correlation with returns):
{hist}

{novelty_note}
REJECTED (fix the cause, do not repeat):
{rej}

Reply with a JSON array only, one object per signal:
[{{"name": "short_snake_case", "formula": "...", "hypothesis": "why it should work"}}]"""


def _novelty_note(over: Sequence[tuple[str, int]], unused: Sequence[str]) -> str:
    """Dev-only field usage shares (integer percent) over the recent trials, with a nudge away."""
    if not over:
        return ""
    used = ", ".join(f"{f} ({pct}%)" for f, pct in over)
    note = f"OVER-EXPLORED (share of your recent formulas using each field): {used}.\n"
    note += (
        "Move away from these: use different fields and structures. A formula whose ranks "
        "correlate 0.9 or more with an earlier one is rejected as a duplicate, so swapping "
        "Rank for Scale or one value proxy for another is wasted.\n"
    )
    if unused:
        note += f"Barely used lately: {', '.join(unused)}.\n"
    return note


def _json_arrays(text: str) -> list[object]:
    """Every JSON array that decodes cleanly, scanning from each '['."""
    dec = json.JSONDecoder()
    found: list[object] = []
    for m in re.finditer(r"\[", text):
        try:
            obj, _ = dec.raw_decode(text, m.start())
        except json.JSONDecodeError:
            continue
        if isinstance(obj, list):
            found.append(obj)
    return found


def parse_proposals(text: str) -> list[Proposal]:
    """The last JSON array of proposals in a reply; tolerant of fences, prose and reasoning.

    Placeholder formulas copied from the instructions ("...") are skipped.
    """
    for items in reversed(_json_arrays(text.translate(_QUOTES))):
        out = []
        for it in items if isinstance(items, list) else []:
            if not (isinstance(it, dict) and isinstance(it.get("formula"), str)):
                continue
            formula = it["formula"].strip()
            if not formula or set(formula) <= {".", " "}:
                continue
            out.append(
                Proposal(
                    name=str(it.get("name", ""))[:60],
                    formula=formula,
                    hypothesis=str(it.get("hypothesis", ""))[:300],
                )
            )
        if out:
            return out
    return []
