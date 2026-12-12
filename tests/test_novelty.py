"""Duplicate detection, candidate pruning and the over-explored summary."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import pytest

from sieve import dsl, novelty, panel, pipeline, research
from sieve.agent import loop, prompts
from sieve.registry import Period, Registry, Splits

SPLITS = Splits(
    dev=(dt.date(2010, 1, 1), dt.date(2011, 12, 31)),
    validation=(dt.date(2012, 2, 1), dt.date(2013, 6, 30)),
    holdout=(dt.date(2013, 8, 1), dt.date(2014, 6, 30)),
)


def _dev() -> panel.Panel:
    p = panel.synthetic(n_days=1200, n_names=250, seed=9, planted_ic=0.05, persistence=0.95)
    return p.window(Period.DEV, SPLITS)


def _fp(formula: str, p: panel.Panel):  # type: ignore[no-untyped-def]
    return novelty.fingerprint(research.compute_signal(dsl.parse(formula), p), p)


def test_monotone_transform_is_duplicate_and_distinct_signal_is_not() -> None:
    p = _dev()
    cache = novelty.FingerprintCache()
    cache.add("a", "Rank(turnover)", _fp("Rank(turnover)", p))
    assert cache.duplicate_of(_fp("Rank(Log(turnover))", p)) == "Rank(turnover)"
    assert cache.duplicate_of(_fp("-TS_Return(close, 5)", p)) is None
    assert cache.duplicate_of(_fp("-Rank(turnover)", p)) == "Rank(turnover)"  # |corr|
    assert cache.duplicate_of(_fp("Rank(turnover)", p), exclude="a") is None


class Scripted:
    def __init__(self, formulas: list[str]) -> None:
        self.formulas = formulas
        self.prompts: list[str] = []

    async def __call__(self, system: str, user: str) -> str:
        self.prompts.append(user)
        items = ",".join(
            f'{{"name": "n{i}", "formula": "{f}", "hypothesis": "h"}}'
            for i, f in enumerate(self.formulas)
        )
        return f"[{items}]"


async def test_duplicate_is_logged_but_never_a_candidate_and_survives_restarts(
    tmp_path: Path,
) -> None:
    dev, reg = _dev(), Registry(tmp_path)
    await loop.discover(Scripted(["Rank(turnover)"]), dev, reg, iterations=1)
    # A fresh run (empty state) warms its cache from the registry.
    llm = Scripted(["Rank(Log(turnover))"])
    st = await loop.discover(llm, dev, reg, iterations=1)
    assert ("Rank(Log(turnover))", "duplicate of Rank(turnover)") in st.rejected
    assert not st.accepted
    dups = [t for t in reg.trials() if t.get("duplicate_of")]
    assert [t["duplicate_of"] for t in dups] == ["Rank(turnover)"]
    assert reg.n_trials(Period.DEV) == 2  # the duplicate still counts as a trial


async def test_prune_against_validated_and_within_batch(tmp_path: Path) -> None:
    p = panel.synthetic(n_days=1200, n_names=250, seed=9, planted_ic=0.05, persistence=0.95)
    dev, val = p.window(Period.DEV, SPLITS), p.window(Period.VALIDATION, SPLITS)
    reg = Registry(tmp_path)
    cands = [
        pipeline.Candidate("Rank(Log(turnover))", "h"),
        pipeline.Candidate("Rank(turnover)", "h"),
        pipeline.Candidate("-TS_Return(close, 5)", "h"),
    ]
    await loop.discover(Scripted([c.formula for c in cands]), dev, reg, iterations=1)
    kept, dropped = novelty.prune_candidates(cands, dev, reg)
    assert len(kept) == 2 and len(dropped) == 1
    assert dropped[0][1].startswith("duplicate of ")
    assert "-TS_Return(close, 5)" in [c.formula for c in kept]
    # Once one is validated, its dev twin is pruned from a new batch.
    pipeline.validate([kept[0]], val, reg)
    twin = [
        pipeline.Candidate("Rank(Log(turnover))", "h"),
        pipeline.Candidate("Rank(turnover)", "h"),
    ]
    kept2, dropped2 = novelty.prune_candidates(twin, dev, reg)
    assert len(dropped2) == 1 and dropped2[0][0] != kept[0].formula
    assert [c.formula for c in kept2] == [kept[0].formula]


def test_overexplored_summary_and_prompt_safety() -> None:
    avail = frozenset({"close", "returns", "turnover", "earnings_yield", "accruals"})
    formulas = ["Rank(earnings_yield)", "Scale(earnings_yield)", "Rank(close)"] * 5
    over, unused = novelty.overexplored_fields(formulas, avail)
    assert dict(over)["earnings_yield"] == 67
    assert "turnover" in unused and "returns" not in unused
    text = prompts.build_prompt(3, [], [], "any", overexplored=(over, unused))
    assert "OVER-EXPLORED" in text and "earnings_yield (67%)" in text
    prompts.assert_prompt_safe(text)
    assert "OVER-EXPLORED" not in prompts.build_prompt(3, [], [], "any")


def test_prompt_summary_never_takes_validation_scores() -> None:
    p = _dev()
    s, _ = research.score(dsl.parse("Rank(turnover)"), p, Period.VALIDATION)
    with pytest.raises(PermissionError):
        s.for_prompt()
