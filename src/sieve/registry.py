"""Research periods, the append-only trial log, and the one-shot holdout.

Every formula the agent tries is logged with its dev metrics, so the deflated Sharpe ratio and
FDR use the true number of trials. The holdout can be opened exactly once; the seal records the
exact signal that was tested, so the result cannot be quietly re-run with a different choice.
"""

from __future__ import annotations

import datetime as dt
import itertools
import json
import os
from collections.abc import Iterator
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any


class Period(StrEnum):
    DEV = "dev"
    VALIDATION = "validation"
    HOLDOUT = "holdout"


INDUSTRY_ERAS = 11


@dataclass(frozen=True)
class Splits:
    """Same calendar as drift, so one sealed holdout covers both projects."""

    dev: tuple[dt.date, dt.date] = (dt.date(1990, 1, 1), dt.date(2014, 12, 31))
    validation: tuple[dt.date, dt.date] = (dt.date(2015, 2, 1), dt.date(2020, 12, 31))
    holdout: tuple[dt.date, dt.date] = (dt.date(2021, 2, 1), dt.date(2025, 12, 31))

    def __post_init__(self) -> None:
        spans = [self.dev, self.validation, self.holdout]
        for a, b in spans:
            if a > b:
                raise ValueError("period start after end")
        for (_, end), (start, _) in itertools.pairwise(spans):
            # One month of embargo: longer than the 21-day maximum scoring horizon.
            if (start - end).days < 31:
                raise ValueError("periods must be separated by at least 31 days of embargo")

    @classmethod
    def crypto(cls) -> Splits:
        """Binance daily data starts in late 2017; the holdout is the most recent 28 months."""
        return cls(
            dev=(dt.date(2018, 1, 1), dt.date(2022, 6, 30)),
            validation=(dt.date(2022, 8, 1), dt.date(2024, 6, 30)),
            holdout=(dt.date(2024, 8, 1), dt.date(2026, 11, 30)),
        )

    @classmethod
    def stocks(cls) -> Splits:
        """Alpaca's free history starts in 2016; 252 sessions of warm-up precede dev."""
        return cls(
            dev=(dt.date(2017, 1, 3), dt.date(2021, 12, 31)),
            validation=(dt.date(2022, 2, 1), dt.date(2023, 12, 29)),
            holdout=(dt.date(2024, 2, 1), dt.date(2026, 11, 30)),
        )

    @classmethod
    def sp500yf(cls) -> Splits:
        """Same dev dates as stocks, so the two universes are compared on the same days.

        Yahoo history here starts in 2012 (NVIDIA's start) and ends 2025-12-31 (NVIDIA's end), so
        the holdout is cut at the end of the download. This panel is for the NVIDIA comparison,
        not for discovery; the holdout is never opened on it.
        """
        return cls(
            dev=(dt.date(2017, 1, 3), dt.date(2021, 12, 31)),
            validation=(dt.date(2022, 2, 1), dt.date(2023, 12, 29)),
            holdout=(dt.date(2024, 2, 1), dt.date(2025, 12, 31)),
        )

    @classmethod
    def perp(cls) -> Splits:
        """USDT-M perpetual archives start in 2020-01; 252 days of warm-up precede dev."""
        return cls(
            dev=(dt.date(2020, 10, 1), dt.date(2023, 6, 30)),
            validation=(dt.date(2023, 8, 1), dt.date(2024, 12, 31)),
            holdout=(dt.date(2025, 2, 1), dt.date(2026, 11, 30)),
        )

    @classmethod
    def industry(cls, era: int) -> Splits:
        """Era 1 to 11 of the industry portfolios: nine years each from July 1927 (decision 50).

        Five years of development, a month of embargo, then validation to the end of the ninth
        year. There is no holdout: the date is past any data, so opening it fails.
        """
        if not 1 <= era <= INDUSTRY_ERAS:
            raise ValueError(f"era must be 1 to {INDUSTRY_ERAS}")
        y = 1927 + 9 * (era - 1)
        never = dt.date(2999, 1, 1)
        return cls(
            dev=(dt.date(y, 7, 1), dt.date(y + 5, 6, 30)),
            validation=(dt.date(y + 5, 8, 1), dt.date(y + 9, 6, 30)),
            holdout=(never, never),
        )

    def bounds(self, period: Period) -> tuple[dt.date, dt.date]:
        return {
            Period.DEV: self.dev,
            Period.VALIDATION: self.validation,
            Period.HOLDOUT: self.holdout,
        }[period]


class HoldoutAlreadyUsedError(RuntimeError):
    pass


@dataclass(frozen=True)
class HoldoutToken:
    """Proof that the seal was broken for this signal; required to load holdout data."""

    signal_id: str
    opened_at: str


# Holdouts already read, by dataset. Seals live in one run directory each, so without this list a
# second study with its own directory could open the same data again. Add a line at every opening.
OPENED = {
    "crypto": "decision 25",
    "perp": "decision 25",
    "stocks": "decision 31",
    "gaps": "decision 36",
}


def refuse_if_opened(dataset: str) -> None:
    if dataset in OPENED:
        raise HoldoutAlreadyUsedError(f"the {dataset} holdout was opened: {OPENED[dataset]}")


class Registry:
    def __init__(self, root: Path) -> None:
        self.root = root
        root.mkdir(parents=True, exist_ok=True)
        self.trials_path = root / "trials.jsonl"
        self.seal_path = root / "holdout_seal.json"

    def log_trial(self, record: dict[str, Any]) -> None:
        line = json.dumps({"logged_at": _now(), **record}, sort_keys=True, default=str)
        with self.trials_path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
            f.flush()
            os.fsync(f.fileno())

    def trials(self) -> Iterator[dict[str, Any]]:
        if not self.trials_path.exists():
            return
        with self.trials_path.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)

    def n_trials(self, period: Period = Period.DEV) -> int:
        return sum(1 for t in self.trials() if t.get("period") == period.value)

    def open_holdout(self, signal_id: str, description: str) -> HoldoutToken:
        """Break the seal once. Exclusive creation makes a second call fail even across runs."""
        token = HoldoutToken(signal_id, _now())
        try:
            fd = os.open(self.seal_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o444)
        except FileExistsError:
            prior = json.loads(self.seal_path.read_text(encoding="utf-8"))
            raise HoldoutAlreadyUsedError(
                f"holdout already opened at {prior['opened_at']} for {prior['signal_id']}"
            ) from None
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(
                {"signal_id": signal_id, "opened_at": token.opened_at, "description": description},
                f,
            )
        return token


def _now() -> str:
    return dt.datetime.now(dt.UTC).isoformat(timespec="seconds")
