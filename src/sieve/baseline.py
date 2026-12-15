"""Random-formula baseline: the non-LLM proposal source for the "does the LLM help?" ablation.

Samples valid DSL expressions from the grammar and plugs into the same discovery loop as the
LLM (`loop.discover_with`), so scoring, the dev gate, duplicate rejection and trial logging are
the same code. Two modes:

- `uniform`: every available field is equally likely at every leaf.
- `matched`: leaves draw fields with the marginal frequencies the LLM used (counted from an
  existing registry's dev formulas), so the ablation isolates composition from field choice.

Output is a pure function of (fields, mode, seed, weights): no clock, no global RNG.
"""

from __future__ import annotations

import math
import random
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path

from sieve import dsl
from sieve.agent import loop, prompts
from sieve.registry import Period, Registry

MAX_DEPTH = 3  # operator nesting; leaves are fields
WINDOWS = (5, 10, 21, 63, 126, 252)  # the values the LLM typically uses
LEAF_PROB = 0.2  # chance of stopping early below the root, so shapes vary
MAX_TRIES = 200  # resamples before giving up on one formula (node-count rejects are rare)

MODES = ("uniform", "matched")
GENERATORS = ("llm", "llm-rerun", "random-uniform", "random-matched")

# Operator groups by signature, all spelled as the DSL canonical names.
_ELEMENTWISE = ("Abs", "Sign", "Log", "Sqrt", "Inv")
_CROSS_SECTION = ("Rank", "CS_Zscore", "CS_Demean", "Scale")
_WINDOWED = (
    "Delay",
    "TS_Delta",
    "TS_Return",
    "TS_Mean",
    "TS_Sum",
    "TS_Std",
    "TS_Skew",
    "TS_Zscore",
    "TS_Min",
    "TS_Max",
    "TS_Argmin",
    "TS_Argmax",
    "TS_Rank",
    "Decay_Linear",
    "EMA",
)
_WINDOWED_PAIR = ("TS_Corr", "TS_Cov", "TS_Beta")
_BINARY = ("+", "-", "*", "/")
_KINDS = (
    ("leaf_op", 3),  # elementwise / cross-sectional / negation of one sub-expression
    ("windowed", 5),
    ("windowed_pair", 1),
    ("binary", 4),
    ("minmax", 1),
    ("power", 1),
    ("winsorize", 1),
    ("if_then_else", 1),
)


class RandomGenerator:
    """Seeded sampler of valid formulas over `fields`."""

    def __init__(
        self,
        fields: frozenset[str],
        *,
        mode: str = "uniform",
        seed: int = 0,
        weights: Mapping[str, float] | None = None,
        max_depth: int = MAX_DEPTH,
    ) -> None:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        self.fields = fields
        self.names = sorted(fields)
        if not self.names:
            raise ValueError("no fields to sample from")
        if mode == "matched":
            if weights is None:
                raise ValueError("matched mode needs field weights from a registry")
            w = [float(weights.get(f, 0.0)) for f in self.names]
            if not any(x > 0 for x in w):
                raise ValueError("no field of the dataset appears in the reference registry")
            self.weights: list[float] | None = w
        else:
            self.weights = None
        self.mode = mode
        self.max_depth = max_depth
        self.rng = random.Random(seed)
        self._kinds = [k for k, _ in _KINDS]
        self._kind_w = [w for _, w in _KINDS]

    def _field(self) -> str:
        return self.rng.choices(self.names, weights=self.weights)[0]

    def _window(self) -> int:
        return self.rng.choice(WINDOWS)

    def _gen(self, depth: int, root: bool = False) -> str:
        if depth == 0 or (not root and self.rng.random() < LEAF_PROB):
            return self._field()
        d = depth - 1
        kind = self.rng.choices(self._kinds, weights=self._kind_w)[0]
        r = self.rng
        if kind == "leaf_op":
            op = r.choice((*_ELEMENTWISE, *_CROSS_SECTION, "NEG"))
            x = self._gen(d)
            out = f"-({x})" if op == "NEG" else f"{op}({x})"
        elif kind == "windowed":
            out = f"{r.choice(_WINDOWED)}({self._gen(d)}, {self._window()})"
        elif kind == "windowed_pair":
            out = f"{r.choice(_WINDOWED_PAIR)}({self._gen(d)}, {self._gen(d)}, {self._window()})"
        elif kind == "binary":
            out = f"({self._gen(d)} {r.choice(_BINARY)} {self._gen(d)})"
        elif kind == "minmax":
            out = f"{r.choice(('Max', 'Min'))}({self._gen(d)}, {self._gen(d)})"
        elif kind == "power":
            out = f"Power({self._gen(d)}, {r.choice((0.5, 2))})"
        elif kind == "winsorize":
            out = f"Winsorize({self._gen(d)}, {r.choice((2, 3))})"
        else:
            cond = f"({self._gen(d)} {r.choice('<>')} {self._gen(d)})"
            out = f"If_Then_Else({cond}, {self._gen(d)}, {self._gen(d)})"
        return out

    def sample(self) -> str:
        """One formula that parses against `fields` (resampled until it does)."""
        for _ in range(MAX_TRIES):
            text = self._gen(self.max_depth, root=True)
            try:
                dsl.parse(text, self.fields)
            except dsl.FormulaError:
                continue
            return text
        raise RuntimeError("could not sample a valid formula")  # pragma: no cover

    def sample_distinct(self, n: int, exclude: set[str] | None = None) -> list[str]:
        """n formulas with distinct formula ids, none in `exclude` (ids); updates `exclude`."""
        seen = exclude if exclude is not None else set()
        out: list[str] = []
        while len(out) < n:
            text = self.sample()
            fid = dsl.formula_id(dsl.parse(text, self.fields))
            if fid not in seen:
                seen.add(fid)
                out.append(text)
        return out


def field_weights(formulas: Sequence[str], fields: frozenset[str]) -> dict[str, float]:
    """Share of each field among all field leaves of the parsable formulas."""
    counts: Counter[str] = Counter()
    for f in formulas:
        try:
            node = dsl.parse(f, fields)
        except dsl.FormulaError:
            continue
        counts.update(_leaves(node))
    total = sum(counts.values())
    return {k: v / total for k, v in counts.items()} if total else {}


def _leaves(node: dsl.Node) -> list[str]:
    if isinstance(node, dsl.Field):
        return [node.name]
    if isinstance(node, dsl.Call):
        return [leaf for a in node.args for leaf in _leaves(a)]
    return []


def registry_field_weights(registry: Registry, fields: frozenset[str]) -> dict[str, float]:
    """Field marginals of the dev formulas in a registry (every logged trial counts once)."""
    unique = dict.fromkeys(
        str(t["formula"]) for t in registry.trials() if t.get("period") == Period.DEV.value
    )
    return field_weights(list(unique), fields)


def random_proposer(
    gen: RandomGenerator, trials: int, per_iteration: int, *, seen: set[str] | None = None
) -> loop.Proposer:
    """Proposal source emitting exactly `trials` formulas in batches of `per_iteration`."""
    emitted = 0
    known = seen if seen is not None else set()

    async def propose(st: loop.DiscoveryState, it: int) -> list[prompts.Proposal]:
        nonlocal emitted
        n = min(per_iteration, trials - emitted)
        if n <= 0:
            return []
        formulas = gen.sample_distinct(n, known | st.seen)
        known.update(dsl.formula_id(dsl.parse(f, gen.fields)) for f in formulas)
        emitted += n
        return [
            prompts.Proposal(f"random{emitted - n + i}", f, f"random baseline ({gen.mode})")
            for i, f in enumerate(formulas, start=1)
        ]

    return propose


def iterations_for(trials: int, per_iteration: int) -> int:
    return math.ceil(trials / per_iteration)


def run_dir(base: Path, generator: str, tag: str = "") -> Path:
    """Where a generator's trials live: the LLM keeps `base`; random runs get a sibling dir
    `<base>-random-<mode>`, so their trials never enter the LLM's multiple-testing family.
    A non-empty `tag` (a replication: another seed or model) gets its own sibling dir and family."""
    if tag and not re.fullmatch(r"[a-z0-9][a-z0-9.-]{0,40}", tag):
        raise ValueError("tag must be lowercase letters, digits, dots or dashes")
    if generator not in GENERATORS:
        raise ValueError(f"generator must be one of {GENERATORS}")
    if generator == "llm":
        name = base.name
    elif generator == "llm-rerun":  # a fresh LLM run on the final configuration (ablation arm)
        name = f"{base.name}-llm-rerun"
    else:
        name = f"{base.name}-random-{generator.removeprefix('random-')}"
    return base.with_name(f"{name}-{tag}" if tag else name)
