"""Decisions 50 and 53: the industry panels' timing and the across-era test. Synthetic data only."""

import datetime as dt
import itertools
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import era_test as et

from sieve import dsl, industry, panel, research
from sieve.agent import prompts
from sieve.registry import INDUSTRY_ERAS, Period, Splits

N = 40


def write_raw(raw: Path, first: dt.date, last: dt.date, late: int = 0) -> np.ndarray:
    """French-format files with random returns; industry 0 has no returns on the first `late` days.

    Firm counts are 1 and firm size is the month as YYYYMM, book-to-market is the year, so a test
    can read off which row a panel used.
    """
    rng = np.random.default_rng(0)
    days = [first + dt.timedelta(d) for d in range((last - first).days + 1)]
    days = [d for d in days if d.weekday() < 5]
    ret = rng.normal(0, 1, (len(days), N)).round(2)
    ret[:late, 0] = -99.99
    head = "," + ",".join(f"I{i:02d}" for i in range(N))

    def block(title: str, rows: list[str]) -> str:
        return f"  {title}\n{head}\n" + "\n".join(rows) + "\n\n\n"

    def fill(key: object, v: object) -> str:
        return f"{key}, " + ", ".join([str(v)] * N)

    r = [f"{d:%Y%m%d}, " + ", ".join(map(str, x)) for d, x in zip(days, ret.tolist(), strict=True)]
    raw.mkdir(parents=True, exist_ok=True)
    (raw / industry.DAILY).write_text(
        "note\n\n"
        + block("Average Value Weighted Returns -- Daily", r)
        + block("Average Equal Weighted Returns -- Daily", r[:3])
    )
    months = sorted({d.year * 100 + d.month for d in days})
    years = range(first.year, last.year + 1)
    (raw / industry.MONTHLY).write_text(
        "note\n\n"
        + block("Number of Firms in Portfolios", [fill(m, 1) for m in months])
        + block("Average Firm Size", [fill(m, m) for m in months])
        + block("Sum of BE / Sum of ME", [fill(f"  {y}", y) for y in years])
    )
    return ret


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> tuple[panel.Panel, np.ndarray]:
    d = tmp_path_factory.mktemp("french")
    s = Splits.industry(1)
    ret = write_raw(d / "raw", dt.date(1926, 7, 1), dt.date(1936, 12, 31), late=300)
    return panel.load(industry.build(d / "raw", d / "p", s.dev[0], s.validation[1])), ret


def test_each_field_uses_only_what_was_public(built: tuple[panel.Panel, np.ndarray]) -> None:
    p, _ = built
    d = p.dates.astype("datetime64[D]").tolist()
    i = next(k for k, x in enumerate(d) if (x.year, x.month) == (1930, 1))
    assert p.fields["mktcap"][i, 1] == pytest.approx(192912e6)
    jun = next(k for k, x in enumerate(d) if (x.year, x.month) == (1931, 6))
    jul = next(k for k, x in enumerate(d) if (x.year, x.month) == (1931, 7))
    assert p.fields["book_to_market"][jun, 1] == 1930
    assert p.fields["book_to_market"][jul, 1] == 1931


def test_era_is_cut_at_both_ends_and_the_index_restarts(
    built: tuple[panel.Panel, np.ndarray],
) -> None:
    p, _ = built
    assert p.dates[panel.WARMUP_DAYS] == np.datetime64("1927-07-01")
    assert p.dates[-1] == np.datetime64("1936-06-30")
    first = p.fields["close"][0, 1:] / (1 + p.fields["returns"][0, 1:])
    assert first == pytest.approx(np.full(N - 1, 100.0), rel=1e-5)


def test_membership_is_decided_the_day_before(built: tuple[panel.Panel, np.ndarray]) -> None:
    p, _ = built
    start = int(np.flatnonzero(np.isfinite(p.fields["returns"][:, 0]))[0])
    assert start > 0
    assert not p.universe[start, 0]
    assert p.universe[start + 1, 0]
    assert np.isnan(p.fields["close"][start - 1, 0])


def test_changing_the_future_changes_no_past_signal(
    built: tuple[panel.Panel, np.ndarray], tmp_path: Path
) -> None:
    p, _ = built
    s = Splits.industry(1)
    write_raw(tmp_path / "raw", dt.date(1926, 7, 1), dt.date(1936, 12, 31), late=300)
    f = tmp_path / "raw" / industry.DAILY
    lines = f.read_text().splitlines()
    cut = next(i for i, x in enumerate(lines) if x.startswith("19300102"))
    lines[cut : cut + 50] = [
        x.split(",")[0] + "," + ",".join(["9.0"] * N) for x in lines[cut : cut + 50]
    ]
    f.write_text("\n".join(lines))
    q = panel.load(industry.build(tmp_path / "raw", tmp_path / "p", s.dev[0], s.validation[1]))
    i = int(np.searchsorted(p.dates, np.datetime64("1930-01-02")))
    for name in p.fields:
        assert np.array_equal(p.fields[name][:i], q.fields[name][:i], equal_nan=True), name


def test_costs_are_the_flat_charge(built: tuple[panel.Panel, np.ndarray]) -> None:
    p, _ = built
    dev = p.window(Period.DEV, Splits.industry(1))
    s, _ = research.score(dsl.parse("TS_Mean(returns, 5)"), dev, Period.DEV)
    b = s.backtest
    ppy = dev.periods_per_year
    # turnover is one-way (half the traded weight), and every traded dollar pays COST
    assert b.cost_drag_annual == pytest.approx(2 * b.turnover_daily * industry.COST * ppy, rel=1e-3)


def test_the_model_is_not_told_the_period(built: tuple[panel.Panel, np.ndarray]) -> None:
    p, _ = built
    text = prompts.build_prompt(
        5, [], [], et.THEME, fields=p.available_fields, universe=p.universe_note, quantile=0.3
    )
    prompts.assert_prompt_safe(text)
    assert not any(str(y) in text for y in range(1920, 2030))
    assert "- adv" not in text


def test_eras_do_not_overlap_and_have_no_holdout() -> None:
    s = [Splits.industry(k) for k in range(1, INDUSTRY_ERAS + 1)]
    assert all(a.validation[1] < b.dev[0] for a, b in itertools.pairwise(s))
    assert s[-1].validation[1] == dt.date(2026, 6, 30)
    with pytest.raises(ValueError, match="era must be"):
        Splits.industry(INDUSTRY_ERAS + 1)


def test_sign_flip_is_exact_and_its_interval_agrees() -> None:
    assert et.sign_flip_p(np.arange(1.0, 12.0)) == pytest.approx(2 / 2**11)
    rng = np.random.default_rng(3)
    for _ in range(20):
        d = rng.normal(0.6, 1, 11)
        lo, hi = et.sign_flip_interval(d)
        assert lo < d.mean() < hi
        assert (et.sign_flip_p(d) <= et.ALPHA) == (lo > 0 or hi < 0)


def finish(rounds: int, extra_eras: int = 0) -> None:
    """Fake finished LLM searches: `rounds` in every era, then one more in the first eras only."""
    for k, tag in enumerate(et.TAGS["llm"]):
        for era in et.ERAS[: len(et.ERAS) if k < rounds else extra_eras if k == rounds else 0]:
            run = et.run_path("llm", era, tag)
            (run / "registry").mkdir(parents=True)
            (run / "candidates.json").write_text("[]")
            (run / "registry" / "trials.jsonl").write_text('{"period": "dev"}\n' * et.TRIALS)


BEFORE, AFTER = et.DEADLINE, et.DEADLINE + dt.timedelta(1)


@pytest.mark.parametrize(
    ("rounds", "today", "used"),
    [(16, BEFORE, 16), (15, BEFORE, None), (15, AFTER, 15), (8, AFTER, 8), (7, AFTER, None)],
)
def test_only_complete_rounds_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rounds: int, today: dt.date, used: int | None
) -> None:
    monkeypatch.setattr(et, "ROOT", tmp_path)
    finish(rounds, extra_eras=5)
    if used is None:
        with pytest.raises(SystemExit, match="not enough"):
            et.rounds_to_use(today)
    else:
        assert et.rounds_to_use(today) == et.TAGS["llm"][:used]


def test_analysis_refuses_until_every_search_is_finished(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(et, "ROOT", tmp_path)
    with pytest.raises(SystemExit, match="not enough"):
        et.analyze(1)
    finish(16)
    with pytest.raises(SystemExit, match="not finished"):
        et.analyze(1)


def test_a_different_served_model_stops_the_searches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(et, "ROOT", tmp_path)
    monkeypatch.setattr(et, "other_model_served", lambda: True)
    monkeypatch.setattr(et.subprocess, "run", lambda *a, **k: pytest.fail("a search was started"))
    et.search(("llm", "industry01", "e01"))
    assert (tmp_path / "STOP").exists()
