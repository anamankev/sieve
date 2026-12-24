"""Freeze every development-gate candidate of decisions 46 and 47 for scoring on future data.

    uv run python scripts/forward_freeze.py          # writes docs/forward/candidates.json
    uv run python scripts/forward_freeze.py check    # fails if the frozen file changed

The file lists, for each search, the candidates that were sent to validation, including searches
with none. Its SHA-256 is recorded in the decision log, so later scoring cannot pick signals.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path("runs/confirm")
OUT = Path("docs/forward/candidates.json")
ARMS = {
    "llm": ("", "llm-rerun-c"),
    "uniform": ("", "random-uniform-c"),
    "pilot": ("", "random-matched-c"),
    "own": ("own", "random-matched-o"),
}


def digest(path: Path = OUT) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def collect() -> dict[str, dict[str, dict[str, list[str]]]]:
    out: dict[str, dict[str, dict[str, list[str]]]] = {}
    for market in ("perp", "crypto"):
        out[market] = {}
        for arm, (sub, stem) in ARMS.items():
            runs = sorted((ROOT / sub).glob(f"{market}-{stem}[0-9]*"))
            out[market][arm] = {
                r.name: [x["formula"] for x in json.loads((r / "validation.json").read_text())]
                for r in runs
            }
    return out


def main() -> None:
    if sys.argv[1:] == ["check"]:
        log = Path("docs/decisions.md").read_text()
        if digest() not in log:
            raise SystemExit("the frozen candidates do not match the decision log")
        print("frozen candidates match the decision log")
        return
    if OUT.exists():
        raise SystemExit(f"{OUT} is already frozen")
    data = collect()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(data, indent=0, sort_keys=True) + "\n")
    for market, arms in data.items():
        print(market, {a: (len(v), sum(map(len, v.values()))) for a, v in arms.items()})
    print(digest())


if __name__ == "__main__":
    main()
