"""Redundancy control: dev-signal fingerprints, duplicate detection, candidate pruning.

A signal's fingerprint is its daily cross-sectional ranks on the dev period, thinned to at most
`MAX_NAMES` columns and every `DAY_STEP`-th day (float16), which keeps hundreds of them in
memory. Two signals are the same bet when their mean daily rank correlation has |corr| >=
`DUPLICATE_CORR`. Everything here reads dev data only.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable, Sequence
from typing import Protocol

from sieve import dsl, research
from sieve.ops import Array
from sieve.panel import Panel
from sieve.registry import Period, Registry

DUPLICATE_CORR = 0.9  # |mean daily rank corr| at or above this: the same signal twice
MAX_NAMES = 400  # fingerprint columns; ranks are taken over the full universe first
DAY_STEP = 2  # fingerprint rows
RECENT_TRIALS = 50  # window for the over-explored field summary
OVERUSED_SHARE = 0.4  # a field in at least this share of recent formulas is over-explored


class HasFormula(Protocol):
    @property
    def formula(self) -> str: ...


def fingerprint(sig: Array, panel: Panel) -> Array:
    ranks = research.daily_ranks(sig, panel.scored_mask())
    step = max(1, math.ceil(ranks.shape[1] / MAX_NAMES))
    return ranks[::DAY_STEP, ::step]


def correlation(a: Array, b: Array) -> float:
    c = research.rank_correlation(a, b)
    return abs(c) if math.isfinite(c) else 0.0


class FingerprintCache:
    """Fingerprints of dev signals keyed by formula_id."""

    def __init__(self) -> None:
        self._fp: dict[str, tuple[str, Array]] = {}

    def __contains__(self, formula_id: str) -> bool:
        return formula_id in self._fp

    def __len__(self) -> int:
        return len(self._fp)

    def add(self, formula_id: str, formula: str, fp: Array) -> None:
        self._fp[formula_id] = (formula, fp)

    def nearest(self, fp: Array, exclude: str | None = None) -> tuple[str, float] | None:
        """(formula, |corr|) of the most correlated cached signal, if any."""
        best: tuple[str, float] | None = None
        for fid, (formula, other) in self._fp.items():
            if fid == exclude:
                continue
            c = correlation(fp, other)
            if best is None or c > best[1]:
                best = (formula, c)
        return best

    def duplicate_of(self, fp: Array, exclude: str | None = None) -> str | None:
        hit = self.nearest(fp, exclude)
        return hit[0] if hit is not None and hit[1] >= DUPLICATE_CORR else None

    def warm(self, formulas: Iterable[str], panel: Panel) -> None:
        """Fingerprint formulas not cached yet; unparsable or failing ones are skipped."""
        for f in formulas:
            try:
                node = dsl.parse(f, panel.available_fields)
                fid = dsl.formula_id(node)
                if fid not in self:
                    self.add(fid, dsl.canonical(node), fingerprint(_signal(node, panel), panel))
            except (dsl.FormulaError, ValueError, FloatingPointError):
                continue


def _signal(node: dsl.Node, panel: Panel) -> Array:
    return research.compute_signal(node, panel)


def registry_formulas(registry: Registry, period: Period) -> list[str]:
    return [str(t["formula"]) for t in registry.trials() if t.get("period") == period.value]


def _dev_sharpes(registry: Registry) -> dict[str, float]:
    out: dict[str, float] = {}
    for t in registry.trials():
        v = t.get("sharpe_daily_net")
        if t.get("period") == Period.DEV.value and isinstance(v, int | float) and math.isfinite(v):
            out[str(t["formula_id"])] = float(v)
    return out


def prune_candidates[C: HasFormula](
    candidates: Sequence[C], dev: Panel, registry: Registry
) -> tuple[list[C], list[tuple[str, str]]]:
    """Drop candidates >= DUPLICATE_CORR correlated on dev with a validated formula, or with a
    better-Sharpe candidate in the same batch. Returns (kept, [(formula, reason)])."""
    sharpe = _dev_sharpes(registry)
    entries = []
    for c in candidates:
        node = dsl.parse(c.formula, dev.available_fields)
        fid = dsl.formula_id(node)
        entries.append(
            (sharpe.get(fid, float("-inf")), fid, c, fingerprint(_signal(node, dev), dev))
        )
    validated = FingerprintCache()
    validated.warm(registry_formulas(registry, Period.VALIDATION), dev)
    kept_cache = FingerprintCache()
    kept: list[C] = []
    dropped: list[tuple[str, str]] = []
    for _, fid, c, fp in sorted(entries, key=lambda e: -e[0]):
        dup = validated.duplicate_of(fp, exclude=fid) or kept_cache.duplicate_of(fp, exclude=fid)
        if dup is not None:
            dropped.append((c.formula, f"duplicate of {dup}"))
            continue
        kept_cache.add(fid, c.formula, fp)
        kept.append(c)
    order = {id(c): i for i, c in enumerate(candidates)}
    kept.sort(key=lambda c: order[id(c)])
    return kept, dropped


def overexplored_fields(
    formulas: Sequence[str], available: frozenset[str], recent: int = RECENT_TRIALS
) -> tuple[list[tuple[str, int]], list[str]]:
    """(fields in >= OVERUSED_SHARE of the last `recent` formulas with their percent share,
    available fields not used in that window). Integer percentages only: prompt-safe."""
    window = list(formulas)[-recent:]
    counts: Counter[str] = Counter()
    n = 0
    for f in window:
        try:
            used = dsl.fields_used(dsl.parse(f, available))
        except dsl.FormulaError:
            continue
        n += 1
        counts.update(used)
    if n == 0:
        return [], []
    over = [(f, round(100 * k / n)) for f, k in counts.most_common() if k / n >= OVERUSED_SHARE]
    unused = sorted(f for f in available if f not in counts and f != "returns")
    return over, unused
