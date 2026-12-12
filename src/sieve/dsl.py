"""A small expression language for signals, so model output is parsed and never executed.

Grammar (precedence low to high):
    expr    := cmp
    cmp     := sum (('>' | '<') sum)?
    sum     := product (('+' | '-') product)*
    product := unary (('*' | '/') unary)*
    unary   := '-' unary | atom
    atom    := NUMBER | FIELD | NAME '(' expr (',' expr)* ')' | '(' expr ')'

Operator names are case-insensitive. Scalar arguments (windows, constants) must be numeric
literals, so a window can never be computed from data.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from sieve.ops import BINARY, MAX_WINDOW, OPERATORS, Array, Mask

MAX_DEPTH = 8  # deeper formulas are rarely interpretable and mostly overfit
MAX_NODES = 40  # same reason; also bounds evaluation cost
MAX_LENGTH = 400  # characters
MAX_DECIMALS = 4  # finely tuned constants are a classic overfitting channel

FIELDS = (
    "open",
    "high",
    "low",
    "close",
    "returns",
    "turnover",
    "dollar_volume",
    "mktcap",
    "spread",
    "volatility",
    "adv",
    "trades",
    "taker_buy_ratio",
    "funding",
    "basis",
    "book_to_market",
    "earnings_yield",
    "sales_to_price",
    "gross_profitability",
    "roe",
    "accruals",
    "leverage",
    "asset_growth",
    "sue",
    "days_since_filing",
    "short_volume_ratio",
)

CONSTANT_OK = frozenset({"MAX", "MIN", "IF_THEN_ELSE"})  # elementwise ops that accept scalars
WINDOW_OPS = frozenset(k for k in OPERATORS if k.startswith("TS_")) | {
    "DELAY",
    "DECAY_LINEAR",
    "EMA",
}
# Windows below these make the statistic undefined (ops raise or return all-NaN).
MIN_WINDOW = {"TS_ZSCORE": 2, "TS_STD": 2, "TS_COV": 2, "TS_SKEW": 3, "TS_CORR": 3, "TS_BETA": 3}

_TOKEN = re.compile(r"\s*(?:(\d+\.\d*|\.\d+|\d+)|([A-Za-z_][A-Za-z0-9_]*)|(.))")


class FormulaError(ValueError):
    """The formula is malformed or violates a limit."""


@dataclass(frozen=True)
class Num:
    value: float


@dataclass(frozen=True)
class Field:
    name: str


@dataclass(frozen=True)
class Call:
    op: str  # canonical OPERATORS key, or a BINARY symbol, or "NEG"
    args: tuple[Node, ...]


Node = Num | Field | Call


def _tokens(text: str) -> list[str]:
    out: list[str] = []
    pos = 0
    text = text.strip()
    while pos < len(text):
        m = _TOKEN.match(text, pos)
        if m is None:  # pragma: no cover - the pattern matches any character
            raise FormulaError(f"cannot tokenize at {pos}")
        tok = m.group(1) or m.group(2) or m.group(3)
        if tok is None:
            break
        if tok.strip():
            out.append(tok)
        pos = m.end()
    return out


class _Parser:
    def __init__(self, tokens: list[str]) -> None:
        self.toks = tokens
        self.i = 0

    def peek(self) -> str | None:
        return self.toks[self.i] if self.i < len(self.toks) else None

    def take(self, expected: str | None = None) -> str:
        tok = self.peek()
        if tok is None or (expected is not None and tok != expected):
            raise FormulaError(f"expected {expected or 'a token'}, got {tok!r}")
        self.i += 1
        return tok

    def expr(self) -> Node:
        left = self.sum()
        if self.peek() in (">", "<"):
            op = self.take()
            left = Call(op, (left, self.sum()))
        return left

    def sum(self) -> Node:
        node = self.product()
        while self.peek() in ("+", "-"):
            op = self.take()
            node = Call(op, (node, self.product()))
        return node

    def product(self) -> Node:
        node = self.unary()
        while self.peek() in ("*", "/"):
            op = self.take()
            node = Call(op, (node, self.unary()))
        return node

    def unary(self) -> Node:
        if self.peek() == "-":
            self.take()
            inner = self.unary()
            return Num(-inner.value) if isinstance(inner, Num) else Call("NEG", (inner,))
        return self.atom()

    def atom(self) -> Node:
        tok = self.take()
        if tok == "(":
            node = self.expr()
            self.take(")")
            return node
        if re.fullmatch(r"\d+\.\d*|\.\d+|\d+", tok):
            return Num(float(tok))
        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", tok):
            if self.peek() == "(":
                self.take("(")
                args = [self.expr()]
                while self.peek() == ",":
                    self.take(",")
                    args.append(self.expr())
                self.take(")")
                key = tok.upper()
                if key not in OPERATORS:
                    raise FormulaError(f"unknown operator {tok}")
                return Call(key, tuple(args))
            name = tok.lower()
            if name not in FIELDS:
                raise FormulaError(f"unknown field {tok}; fields are {', '.join(FIELDS)}")
            return Field(name)
        raise FormulaError(f"unexpected token {tok!r}")


def _check(node: Node, depth: int = 1) -> int:
    """Validate arity and argument kinds; return the node count."""
    if depth > MAX_DEPTH:
        raise FormulaError(f"formula deeper than {MAX_DEPTH}")
    if isinstance(node, Num) and round(node.value, MAX_DECIMALS) != node.value:
        raise FormulaError(f"constants may have at most {MAX_DECIMALS} decimals (no tuned values)")
    if not isinstance(node, Call):
        return 1
    if node.op in OPERATORS:
        op = OPERATORS[node.op]
        if len(node.args) != op.n_arrays + op.n_scalars:
            raise FormulaError(
                f"{op.name} takes {op.n_arrays} series and {op.n_scalars} numeric arguments"
            )
        arrays = node.args[: op.n_arrays]
        if node.op in CONSTANT_OK:
            # Floors, caps and indicator values are fine; the first argument must be a series.
            if isinstance(arrays[0], Num):
                raise FormulaError(f"{op.name}: the first argument must be a series")
        elif any(isinstance(a, Num) for a in arrays):
            raise FormulaError(f"{op.name}: series arguments cannot be constants")
        for a in node.args[op.n_arrays :]:
            if not isinstance(a, Num):
                raise FormulaError(f"{op.name}: numeric arguments must be literal numbers")
            if node.op in WINDOW_OPS and not (
                a.value == int(a.value) and 1 <= a.value <= MAX_WINDOW
            ):
                raise FormulaError(f"{op.name}: window must be an integer in [1, {MAX_WINDOW}]")
            if node.op in MIN_WINDOW and a.value < MIN_WINDOW[node.op]:
                raise FormulaError(f"{op.name}: window must be at least {MIN_WINDOW[node.op]}")
    return 1 + sum(_check(a, depth + 1) for a in node.args)


def parse(text: str, fields: frozenset[str] | None = None) -> Node:
    if len(text) > MAX_LENGTH:
        raise FormulaError(f"formula longer than {MAX_LENGTH} characters")
    p = _Parser(_tokens(text))
    node = p.expr()
    if p.peek() is not None:
        raise FormulaError(f"unexpected trailing token {p.peek()!r}")
    if not fields_used(node):
        raise FormulaError("a formula must use at least one data field")
    if _check(node) > MAX_NODES:
        raise FormulaError(f"formula has more than {MAX_NODES} nodes")
    if fields is not None and (missing := fields_used(node) - fields):
        raise FormulaError(f"field(s) {', '.join(sorted(missing))} not available in this dataset")
    return node


def canonical(node: Node) -> str:
    """One spelling per formula, used for hashing and de-duplication."""
    if isinstance(node, Num):
        v = node.value  # plain notation: 1e+06 would read as an over-precise number in prompts
        return str(int(v)) if v == int(v) else f"{v:.{MAX_DECIMALS}f}".rstrip("0")
    if isinstance(node, Field):
        return node.name
    if node.op == "NEG":
        return f"-({canonical(node.args[0])})"
    if node.op in BINARY:
        return f"({canonical(node.args[0])} {node.op} {canonical(node.args[1])})"
    return f"{OPERATORS[node.op].name}({', '.join(canonical(a) for a in node.args)})"


def formula_id(node: Node) -> str:
    return hashlib.sha256(canonical(node).encode()).hexdigest()[:16]


def fields_used(node: Node) -> set[str]:
    if isinstance(node, Field):
        return {node.name}
    if isinstance(node, Call):
        return set().union(*(fields_used(a) for a in node.args))
    return set()


def evaluate(node: Node, data: Mapping[str, Array], mask: Mask) -> Array:
    """Evaluate on (days x securities) arrays. Infinities become NaN after every step."""
    if isinstance(node, Field):
        return np.asarray(data[node.name], dtype=np.float64)
    if isinstance(node, Num):
        raise FormulaError("constant in a series position")
    if node.op == "NEG":
        out = -evaluate(node.args[0], data, mask)
    elif node.op in BINARY:
        a, b = (_operand(arg, data, mask) for arg in node.args)
        with np.errstate(all="ignore"):
            out = np.asarray(BINARY[node.op](a, b), dtype=np.float64)
    else:
        op = OPERATORS[node.op]
        series = [_operand(a, data, mask) for a in node.args[: op.n_arrays]]
        scalars = [a.value for a in node.args[op.n_arrays :] if isinstance(a, Num)]
        with np.errstate(all="ignore"):
            out = op.fn(*series, mask, *scalars) if op.needs_mask else op.fn(*series, *scalars)
        out = np.asarray(out, dtype=np.float64)
    out = np.array(out, dtype=np.float64, copy=True)
    out[~np.isfinite(out)] = np.nan
    return out


def _operand(node: Node, data: Mapping[str, Array], mask: Mask) -> Array | float:
    return node.value if isinstance(node, Num) else evaluate(node, data, mask)
